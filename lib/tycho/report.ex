defmodule Tycho.Report do
  @moduledoc """
  A run as one self-contained HTML file: to open anywhere, offline, without Livebook, or
  to attach to an issue or a pull request.

      [run | _] = Tycho.Runs.list("runs")
      Tycho.Report.write(run, "report.html")

      # or straight from a recording
      Tycho.Report.write("runs/adam.tycho", "report.html")

  The report holds what the run is (status, duration, hyperparameters, model, data,
  backend, versions, git commit, note, tags, artifacts), its final and best metrics, its
  curves by epoch (training and validation together) and by step, and then the
  analyses its events allow, drawn by the widgets themselves: `Tycho.Kino.Diagnosis`
  (everything found, the findings recorded by calibration, regression and slices included),
  `Tycho.Kino.Health`, `Tycho.Kino.Histograms` (when the weights were recorded),
  `Tycho.Kino.GradientFlow`, `Tycho.Kino.Performance`, `Tycho.Kino.Generations`,
  `Tycho.Kino.Confusion`, `Tycho.Kino.Threshold`, `Tycho.Kino.Calibration`,
  `Tycho.Kino.Regression`, `Tycho.Kino.Labels`, `Tycho.Kino.Anomaly`, `Tycho.Kino.Slices` and `Tycho.Kino.Examples` (when the training
  sent its predictions, see `Tycho.Predictions`),
  and `Tycho.Kino.Graph` (when the recording was given the model).

  The widgets are fed the run's events as in Livebook and the file keeps what they
  show, with their JavaScript inlined: it needs no network and no server. It is a
  picture of the end of the run: the widgets' controls that ask the server for
  something (a Stop button, another epoch of a slider that the widget did not keep)
  do nothing there. Of a long run, the weights and gradients are shown at 60 epochs at
  most, evenly spread, the first and the last among them: the same ones every time. Of a
  network of millions of weights they are fewer, so that the report takes no minutes. The
  network drawn with every weight keeps fewer when it is large, as many as fit in about
  half a million weights (the last epoch always): a network of 270,000 weights is drawn
  at its last epoch only. A metric that became NaN or infinite is said so, with the epoch,
  at the top, in the table and above its curve. The widgets need Kino in the project
  (`{:kino, "~> 0.19"}`); without it the report has the header and
  the curves only.

  Options:
    * `:run`: the name of the run, when a file holds several (default: the last one);
    * `:title`: the report's title (default: the run's name);
    * `:analyses`: which widgets to include, from `:diagnosis`, `:health`, `:histograms`,
      `:gradient_flow`, `:performance`, `:confusion`, `:threshold`, `:calibration`,
      `:regression`, `:labels`, `:anomaly`, `:slices`, `:examples`, `:generations`, `:graph` (default: every one
      the run has the events for);
    * `:smoothing`: of the curves by step, as in `Tycho.Kino.Compare`, from 0 (none) to
      below 1 (default 0.6);
    * `:max_points`: points kept per curve by step (default 2000).
  """

  alias Tycho.{Recorder, Run, Runs}

  @own Tycho.Kino.Assets.files("report.js")
  for {_, path} <- @own, do: @external_resource(path)
  @own_files Map.new(@own, fn {name, path} -> {name, File.read!(path)} end)

  @widgets [
    diagnosis: {Tycho.Kino.Diagnosis, "Diagnosis"},
    health: {Tycho.Kino.Health, "Training health"},
    samples: {Tycho.Kino.Samples, "What it produces"},
    confusion: {Tycho.Kino.Confusion, "Confusion matrix"},
    threshold: {Tycho.Kino.Threshold, "Threshold"},
    calibration: {Tycho.Kino.Calibration, "Calibration"},
    regression: {Tycho.Kino.Regression, "Predicted and actual values"},
    labels: {Tycho.Kino.Labels, "Labels"},
    anomaly: {Tycho.Kino.Anomaly, "Rows not like the others"},
    slices: {Tycho.Kino.Slices, "Where it fails"},
    examples: {Tycho.Kino.Examples, "The examples, one by one"},
    performance: {Tycho.Kino.Performance, "Performance"},
    histograms: {Tycho.Kino.Histograms, "Weights"},
    gradient_flow: {Tycho.Kino.GradientFlow, "Gradient flow"},
    generations: {Tycho.Kino.Generations, "Generations"},
    graph: {Tycho.Kino.Graph, "The network"}
  ]

  # Of the epochs whose weights were recorded, those the panels of weights show at most.
  @epochs_shown 60

  # The network drawn with every weight, at as many epochs as fit in this many numbers
  # (about 10 bytes each in the file): the last one always, the first when two fit.
  @graph_numbers 500_000

  @sample_bytes 6_000_000

  @options ~w(run title analyses smoothing max_points)a

  @doc """
  Writes the report of `run` (a `Tycho.Run` or a recording's path) to `path`, and
  returns `path`. See the module documentation for the options.
  """
  def write(run, path, opts \\ []) do
    unless is_binary(path),
      do:
        raise(
          ArgumentError,
          "Tycho.Report.write/3: the path of the file to write, got: #{inspect(path)}"
        )

    if File.dir?(path),
      do:
        raise(ArgumentError, "Tycho.Report.write/3: #{path} is a folder: give the file to write")

    html = html(run, opts)
    File.mkdir_p!(Path.dirname(path))
    File.write!(path, html)
    path
  end

  @doc """
  The report of a training as a page that follows it while it trains, for a script or a
  training in Python with no notebook open:

      Tycho.Report.serve("runs")
      #=> %{url: "http://localhost:4040", pid: #PID<0.312.0>}

  `path` is a recording, there already or yet to be written, or a folder: then the newest one,
  and each new training takes the place of the one before. The report is written again as the
  recording grows, every two seconds at most (less often when it takes long to write), and the page
  shows it with the reader where they were. Once they press something in it (a tab, an epoch), it
  waits for them to ask for what is new.

  Only this machine reaches it. For a training on another, open a tunnel
  (`ssh -L 4040:localhost:4040 gpu-box`) and the same address here.

  Options: `:port` (default: the first free one from 4040) and those of `write/3`. It goes on until
  `GenServer.stop(pid)`, or the end of the script. From a shell: `mix tycho watch runs`
  (see `Tycho.CLI`).
  """
  def serve(path, opts \\ []), do: Tycho.Report.Server.start(path, opts)

  @doc false
  # What is wrong in the options, before there is a run.
  def check!(opts) do
    title!(opts[:title])
    positive!(opts[:max_points], :max_points)
    smoothing!(opts[:smoothing])
    if opts[:analyses], do: Enum.each(List.wrap(opts[:analyses]), &kind!/1)
    :ok
  end

  @doc "The report of `run` as an HTML string. See `write/3`."
  def html(run, opts \\ []) do
    Tycho.Args.options!(opts, @options, "Tycho.Report")
    run = resolve(run, opts[:run])
    kinds = widgets(run, opts[:analyses])
    title = title!(opts[:title]) || to_string(run.name || "run")

    shown = for kind <- kinds, do: {kind, @widgets[kind]}

    {steps, changes} = steps(run, positive!(opts[:max_points], :max_points) || 2000)
    directions = Run.directions(Map.keys(steps), run.modes)

    header = %{
      title: title,
      generated_at: DateTime.utc_now(),
      run: run |> Run.to_json() |> Map.update!(:directions, &Map.merge(directions, &1)),
      steps: steps,
      changes: changes,
      smoothing: smoothing!(opts[:smoothing]),
      sections: for({kind, {_, t}} <- shown, do: %{id: to_string(kind), title: t})
    }

    snapshots = snapshots(run, kinds)

    widgets =
      for {kind, {module, section}} <- shown do
        %{
          id: to_string(kind),
          title: section,
          module: module,
          payload: Map.fetch!(snapshots, kind)
        }
      end

    page(title, header, widgets)
  end

  @doc false
  def resolve(run, name)

  def resolve(%Run{} = run, nil), do: run

  def resolve(%Run{} = run, name) do
    if to_string(run.name) == to_string(name),
      do: run,
      else: raise(ArgumentError, "the run is #{inspect(run.name)}, not #{inspect(name)}")
  end

  def resolve(path, name) when is_binary(path) do
    if File.dir?(path) do
      raise ArgumentError,
            "#{path} is a folder: give one of its recordings, or a run of Tycho.Runs.list/1"
    end

    runs = Runs.read(path)

    found =
      if name,
        do: runs |> Enum.filter(&(to_string(&1.name) == to_string(name))) |> List.last(),
        else: List.last(runs)

    has =
      case runs do
        [] -> "it has none: not a recording, or nothing was written to it yet"
        _ -> "it has: #{runs |> Enum.map(&inspect(&1.name)) |> Enum.join(", ")}"
      end

    found ||
      raise ArgumentError, "no run #{if name, do: "named #{inspect(name)} "}in #{path} (#{has})"
  end

  def resolve(other, _name) do
    raise ArgumentError,
          "Tycho.Report: a run (of Tycho.Runs.list/1) or a recording's path, got: #{inspect(other)}"
  end

  defp title!(nil), do: nil
  defp title!(t) when is_binary(t) or is_number(t) or is_atom(t), do: to_string(t)

  defp title!(t),
    do: raise(ArgumentError, "Tycho.Report: title: is a string, got: #{inspect(t)}")

  defp positive!(nil, _), do: nil
  defp positive!(n, _) when is_integer(n) and n > 0, do: n

  defp positive!(n, name),
    do: raise(ArgumentError, "Tycho.Report: #{name}: is a positive integer, got: #{inspect(n)}")

  # Of the curves by step: 0 is none, and 1 would be a flat line at the first value.
  defp smoothing!(nil), do: 0.6
  defp smoothing!(a) when is_number(a) and a >= 0 and a < 1, do: a * 1.0

  defp smoothing!(a),
    do:
      raise(
        ArgumentError,
        "Tycho.Report: smoothing: is a number from 0 (none) to below 1, got: #{inspect(a)}"
      )

  # A run with no file has no events to feed the widgets.
  defp widgets(%Run{path: nil}, _wanted), do: []

  defp widgets(run, wanted) do
    available = Run.analyses(run) -- [:curves]
    kinds = if wanted, do: Enum.map(List.wrap(wanted), &kind!/1), else: available

    if Code.ensure_loaded?(Kino.JS.Live),
      do: Enum.filter(Keyword.keys(@widgets), &(&1 in kinds and &1 in available)),
      else: []
  end

  defp kind!(kind) do
    ((is_atom(kind) or is_binary(kind)) &&
       Enum.find(Keyword.keys(@widgets), &(to_string(&1) == to_string(kind)))) ||
      raise ArgumentError,
            "unknown analysis #{inspect(kind)}; expected one of #{inspect(Keyword.keys(@widgets))}"
  end

  # The metrics by step, `max` points of each, and what was changed while it trained.
  defp steps(%Run{path: nil}, _max), do: {%{}, []}

  defp steps(run, max) do
    {points, ends, changes} =
      run
      |> Recorder.of_run()
      |> Enum.reduce({%{}, %{}, []}, fn
        # The run started again: its steps count from 0 again.
        {_, _, %{type: :start} = meta}, acc ->
          if (meta[:epoch] || 0) > 0, do: acc, else: {%{}, %{}, []}

        {_, m, %{type: :step} = meta}, {points, ends, changes} ->
          {by_metric(points, m, meta[:step]), ends, changes}

        {_, _, %{type: :epoch, epoch: e, step: s}}, {points, ends, changes} ->
          {points, Map.put(ends, e, s), changes}

        {_, _, %{type: :change} = meta}, {points, ends, changes} ->
          case Tycho.Control.told(meta) do
            nil -> {points, ends, changes}
            text -> {points, ends, [{meta[:epoch], meta[:step], text} | changes]}
          end

        _, acc ->
          acc
      end)

    {Map.new(points, fn {k, points} -> {k, points |> Enum.reverse() |> thin(max)} end),
     for(
       {e, s, text} <- Enum.reverse(changes),
       do: %{step: s, at: within(e, s, ends), text: text}
     )}
  end

  defp by_metric(points, m, step) do
    Enum.reduce(m, points, fn
      {k, v}, points when is_number(v) ->
        Map.update(points, to_string(k), [[step, v]], &[[step, v] | &1])

      _, points ->
        points
    end)
  end

  # Where a step of epoch `e` goes on an axis where the end of an epoch is its number, from 1.
  defp within(e, step, ends) when is_integer(e) and is_integer(step) do
    from = if e == 0, do: 0, else: ends[e - 1]
    to = ends[e]

    if is_integer(from) and is_integer(to) and to > from,
      do: e + min(1, max(0, (step - from) / (to - from))),
      else: e + 0.5
  end

  defp within(e, _step, _ends) when is_integer(e), do: e + 0.5
  defp within(_, _, _), do: nil

  defp thin(points, max) when length(points) <= max, do: points

  defp thin(points, max) do
    every = ceil(length(points) / max)
    kept = Enum.take_every(points, every)
    if List.last(kept) == List.last(points), do: kept, else: kept ++ [List.last(points)]
  end

  # These take the model, for the order of its layers (from the input side) or its map.
  @with_model ~w(graph histograms gradient_flow)a

  # Each widget fed the run's events, outside Livebook, and asked for what it shows.
  defp snapshots(_run, []), do: %{}

  defp snapshots(run, kinds) do
    as = "tycho report #{System.unique_integer([:positive])}"
    base = {__MODULE__, make_ref()}

    # What they find in the predictions is for the report's own diagnosis, unless it was found,
    # and recorded, while it trained (another source may have been: the loss spikes).
    said =
      if :findings in run.has,
        do: for({_, _, %{type: :findings, source: s}} <- Recorder.of_run(run), uniq: true, do: s),
        else: []

    findings = fn meta ->
      if meta.source not in said, do: tell(handlers(base), %{}, Map.put(meta, :run, as))
    end

    # What goes through a relay (the weights of each epoch) is held there, and thinned the
    # same way every time, until the whole run was fed.
    {widgets, relays} =
      apply(Tycho.Kino.Relay, :held, [
        fn ->
          for kind <- kinds do
            {module, _} = @widgets[kind]
            opts = [run: as, id: {base, kind}]
            args = if kind in @with_model, do: [Tycho.Run.model(run), opts], else: [opts]
            {kind, Tycho.Diagnosis.reporting(findings, fn -> apply(module, :new, args) end)}
          end
        end,
        @epochs_shown,
        run.epochs || 0
      ])

    try do
      feed(run, as, base, relays)
      apply(Tycho.Kino.Relay, :release, [relays])

      Map.new(widgets, fn {kind, widget} ->
        {kind, fit(kind, widget |> connect() |> named(as, run.name))}
      end)
    after
      for {kind, widget} <- widgets do
        Tycho.stop({base, kind})
        apply(Kino, :terminate_child, [widget.pid])
      end
    end
  end

  # The widgets knew the run by the name of the replay, which some give with each epoch. The
  # long lists, of numbers, are not walked.
  defp named(as, as, name), do: name
  defp named([as], as, name), do: [name]
  defp named([%{} | _] = list, as, name), do: Enum.map(list, &named(&1, as, name))

  defp named(%{} = map, as, name) when not is_struct(map),
    do: Map.new(map, fn {k, v} -> {k, named(v, as, name)} end)

  defp named(other, _as, _name), do: other

  defp fit(:graph, %{history: [first | _] = history} = payload) do
    per =
      Enum.sum(for l <- first.layers, do: length(List.flatten(l.kernel)) + length(l.bias || []))

    keep = max(1, div(@graph_numbers, max(per, 1)))
    %{payload | history: spread(history, keep)}
  end

  # As many samples as fit in half of what a page takes of them.
  defp fit(:samples, %{entries: [_ | _] = entries} = payload) do
    sizes =
      for %{images: %{data: data}} <- entries, do: data |> Enum.map(&byte_size/1) |> Enum.sum()

    keep = if sizes == [], do: 200, else: max(5, div(@sample_bytes, max(1, Enum.max(sizes))))
    %{payload | entries: spread(entries, keep)}
  end

  defp fit(_kind, payload), do: payload

  # `keep` of `list`, evenly spread, the last one always and the first when two are kept.
  defp spread(list, keep) when length(list) <= keep, do: list
  defp spread(list, 1), do: [List.last(list)]

  defp spread(list, keep) do
    n = length(list) - 1
    at = MapSet.new(0..(keep - 1), &round(&1 * n / (keep - 1)))
    for {x, i} <- Enum.with_index(list), i in at, do: x
  end

  # The run's events, to the report's widgets only: straight to their listeners, not
  # through :telemetry, so that no other listener (a terminal, a widget in a notebook)
  # sees this replay.
  defp feed(run, as, base, relays) do
    handlers = handlers(base)

    run
    |> Recorder.of_run()
    |> Enum.each(fn {_, m, meta} ->
      tell(handlers, m, Map.put(meta, :run, as))
      if meta[:params], do: apply(Tycho.Kino.Relay, :sync, [relays])
    end)
  end

  defp handlers(base),
    do: for(%{id: {{^base, _}, _}} = h <- :telemetry.list_handlers([]), do: h)

  defp tell(handlers, m, meta),
    do: for(h <- handlers, do: h.function.(h.event_name, m, meta, h.config))

  # What the widget sends a browser that connects to it. The listeners ran in this
  # process, so their messages to the widget are all before this one.
  defp connect(%{pid: pid, ref: ref}) do
    send(pid, {:connect, self(), %{origin: "tycho_report", ref: ref}})

    receive do
      {:connect_reply, data, %{ref: ^ref}} -> data
    after
      60_000 -> raise "a widget of the report did not answer"
    end
  end

  defp assets(module) do
    %{archive_path: archive} = module.__assets_info__()
    {:ok, files} = :erl_tar.extract(String.to_charlist(archive), [:memory, :compressed])
    Map.new(files, fn {name, content} -> {to_string(name), content} end)
  end

  @doc false
  # The page: `header` (the data of report.js, or nil) and `widgets`, each
  # `%{id:, title:, module:, payload:}` and, optionally, `events: [{event, payload}]` to
  # give the widget after it starts, as Livebook would. `test: true` makes the page check
  # itself (see the loader); the browser tests use it.
  def page(title, header, widgets, opts \\ []) do
    # One copy of each shared module (ui.js, ...); each widget's main.js by its module.
    {own_main, own_files} = Map.pop(@own_files, "main.js")

    {mains, files} =
      widgets
      |> Enum.uniq_by(& &1.module)
      |> Enum.reduce({%{"report" => own_main}, own_files}, fn w, {mains, files} ->
        {main, shared} = Map.pop(assets(w.module), "main.js")
        {Map.put(mains, inspect(w.module), main), Map.merge(files, shared)}
      end)

    data =
      for w <- widgets do
        [
          json_script("tv-p-#{w.id}", w.payload),
          if(w[:events],
            do: json_script("tv-e-#{w.id}", Enum.map(w.events, &Tuple.to_list/1)),
            else: []
          )
        ]
      end

    sections =
      for w <- widgets do
        events = if w[:events], do: ~s( data-events="tv-e-#{w.id}"), else: ""

        """
        <section id="#{escape(w.id)}">
          <h2>#{escape(w.title)}</h2>
          <div class="tv-widget" data-key="#{escape(w.id)}" data-module="#{escape(inspect(w.module))}" data-payload="tv-p-#{w.id}"#{events}></div>
        </section>
        """
      end

    top =
      if header,
        do:
          ~s(<div class="tv-widget" data-key="report" data-module="report" data-payload="tv-report"></div>\n),
        else: ""

    IO.iodata_to_binary([
      """
      <!DOCTYPE html>
      <html lang="en">
      <head>
      <meta charset="utf-8">
      <meta name="viewport" content="width=device-width, initial-scale=1">
      <meta name="generator" content="Tycho">
      <title>#{escape(title)} · Tycho report</title>
      <style>
        body { max-width: 1120px; margin: 32px auto; padding: 0 24px; background: #fff; color: #191919;
          font: 13px/1.45 Inter, system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; -webkit-font-smoothing: antialiased; }
        section { margin: 40px 0; }
        section > h2 { font-size: 17px; font-weight: 600; letter-spacing: -.01em; margin: 0 0 12px; padding-top: 14px; border-top: 1px solid #e3e3e6; }
        .tv-error { color: #c42b2c; white-space: pre-wrap; font-size: 12px; }
        footer { color: #949494; font-size: 12px; margin: 48px 0 12px; }
        @media print { section { break-inside: avoid; } body { margin: 0 auto; } }
      </style>
      </head>
      """,
      ~s(<body#{if opts[:test], do: ~s( data-test="true"), else: ""}>\n),
      """
      <noscript>This report draws its charts with JavaScript: open it in a browser with JavaScript on.</noscript>
      """,
      top,
      sections,
      "<footer>Written by Tycho from the recorded events of the run.</footer>\n",
      json_script("tv-modules", %{mains: mains, files: files}),
      if(header, do: json_script("tv-report", header), else: []),
      data,
      "<script>\n",
      loader(),
      "</script>\n</body>\n</html>\n"
    ])
  end

  defp json_script(id, data) do
    [~s(<script type="application/json" id="#{id}">), Tycho.JSON.encode(data), "</script>\n"]
  end

  defp escape(text) do
    text
    |> to_string()
    |> String.replace("&", "&amp;")
    |> String.replace("<", "&lt;")
    |> String.replace(">", "&gt;")
    |> String.replace("\"", "&quot;")
  end

  # Loads the widgets' modules from the page itself: each file becomes a blob URL, with
  # its imports ("./ui.js") pointed at the blob URLs of those files, and each widget is
  # started as Kino starts it, with a context whose server is gone. On a test page, it
  # then writes what it saw in #tv-result: errors, whether each widget drew, and its tabs.
  defp loader do
    ~S"""
    (async () => {
      const read = id => JSON.parse(document.getElementById(id).textContent);
      const { mains, files } = read("tv-modules");
      const urls = {};
      const blob = src => URL.createObjectURL(new Blob([src], { type: "text/javascript" }));
      const link = src => src.replace(/from\s+"\.\/([a-z0-9_]+\.js)"/g, (_, f) => `from "${file(f)}"`);
      const file = name => urls[name] || (urls[name] = blob(link(files[name])));
      const report = (window.tychoReport = { widgets: {}, errors: [] });
      let current = null;
      const fail = (where, e) => {
        const text = `${where}: ${(e && (e.stack || e.message)) || e}`;
        report.errors.push(text);
        if (current) report.widgets[current].errors.push(text);
      };
      const consoleError = console.error.bind(console);
      console.error = (...args) => { fail("console.error", args.map(String).join(" ")); consoleError(...args); };
      window.addEventListener("error", e => fail("error", e.error || e.message));
      window.addEventListener("unhandledrejection", e => fail("unhandled rejection", e.reason));

      // Headless Chrome under virtual time sometimes gives no animation frame at all: on a
      // test page a frame that does not come in 100 ms is called by a timer. The real
      // one, with its own time, still wins when it comes.
      if (document.body.dataset.test) {
        const raf = window.requestAnimationFrame.bind(window), caf = window.cancelAnimationFrame.bind(window);
        const pending = new Map();
        let next = 1;
        window.requestAnimationFrame = cb => {
          const id = next++;
          const run = t => { if (pending.delete(id)) cb(t); };
          pending.set(id, [raf(run), setTimeout(() => run(performance.now()), 100)]);
          return id;
        };
        window.cancelAnimationFrame = id => {
          const ids = pending.get(id);
          if (ids) { caf(ids[0]); clearTimeout(ids[1]); pending.delete(id); }
        };
      }

      for (const el of document.querySelectorAll(".tv-widget")) {
        const key = (current = el.dataset.key);
        const w = (report.widgets[key] = { errors: [], events: 0, pushed: [] });
        const handlers = {};
        const queue = el.dataset.events ? read(el.dataset.events) : [];
        const ctx = {
          root: el,
          // No server to ask.
          offline: true,
          // As Livebook does, events that came before their handler are handed over as
          // soon as it is registered, inside init, in the order they were sent: from the
          // head of the queue, while the next one has a handler. The rest after init.
          handleEvent(event, fun) {
            (handlers[event] = handlers[event] || []).push(fun);
            while (queue.length && handlers[queue[0][0]]) {
              const [[name, payload]] = queue.splice(0, 1);
              w.events++;
              for (const h of handlers[name]) h(payload);
            }
          },
          // Nobody answers: kept for the tests, which answer and load the page again.
          pushEvent(event, payload) { if (w.pushed.length < 20) w.pushed.push([event, payload === undefined ? null : payload]); },
          handleSync() {}, selectSecret() {},
          importCSS() { return Promise.resolve(); }, importJS() { return Promise.resolve(); },
        };
        try {
          const mod = await import(blob(link(mains[el.dataset.module])));
          await mod.init(ctx, read(el.dataset.payload));
          for (const [event, payload] of queue.splice(0)) {
            for (const fun of handlers[event] || []) await fun(payload);
            report.widgets[key].events++;
          }
        } catch (e) {
          fail(key, e);
          const pre = document.createElement("pre");
          pre.className = "tv-error";
          pre.textContent = `This part of the report could not be drawn: ${(e && e.stack) || e}`;
          el.appendChild(pre);
        }
      }
      current = null;

      if (document.body.dataset.test) {
        // Widgets that draw in an animation frame: two frames (or two seconds), then a moment.
        const frame = () => new Promise(r => requestAnimationFrame(() => r()));
        await Promise.race([frame().then(frame), new Promise(r => setTimeout(r, 2000))]);
        await new Promise(r => setTimeout(r, 500));
        for (const el of document.querySelectorAll(".tv-widget")) {
          const w = report.widgets[el.dataset.key];
          const canvases = [...el.querySelectorAll("canvas")].filter(c => c.width > 0 && c.height > 0);
          w.text = el.innerText.trim().length;
          // What it says, to compare a widget fed event by event with one opened at the end.
          w.content = el.innerText.replace(/\s+/g, " ").trim().slice(0, 6000);
          // Widgets still waiting for data although they were given some.
          w.waiting = /\b(waiting for|No epochs yet|No predictions yet|No data\.)/i.test(el.innerText);
          // A widget that shows an error of its server ("Could not explain: ...").
          w.complaint = el.innerText.split("\n").find(line => /^Could not /.test(line.trim())) || null;
          w.canvases = canvases.length;
          w.painted = canvases.filter(c => {
            try {
              const d = c.getContext("2d").getImageData(0, 0, c.width, c.height).data;
              for (let i = 3; i < d.length; i += 4) if (d[i] !== 0) return true;
              return false;
            } catch (e) { return true; }
          }).length;
          // What is drawn, in a number each, to compare two pages.
          w.drawn = canvases.map(c => {
            try {
              const d = new Uint32Array(c.getContext("2d").getImageData(0, 0, c.width, c.height).data.buffer);
              return d.reduce((h, v) => (Math.imul(h, 31) + v) | 0, 7);
            } catch (e) { return null; }
          });
          w.svgs = el.querySelectorAll("svg").length;
          // The cells of its tables marked as the best of their column.
          w.best = [...el.querySelectorAll("td.best")].map(td => td.innerText.trim());
          // The colored marks beside names (legends, tables), as [name, color].
          w.marks = [...el.querySelectorAll('i[style*="background"]')].map(i => [i.parentElement.innerText.trim(), i.style.background]);
          // A drawing or a button wider than its widget: its end is out of sight.
          const edge = el.getBoundingClientRect().right + 1;
          w.cut = [...canvases, ...el.querySelectorAll("button")].some(c => c.getBoundingClientRect().right > edge);
        }
        // Then each tab of each widget: an error in one shows in no other way.
        for (const el of document.querySelectorAll(".tv-widget")) {
          const w = report.widgets[(current = el.dataset.key)];
          w.tabs = {};
          const button = tab => [...el.querySelectorAll("[data-tab]")].find(b => b.dataset.tab === tab);
          for (const tab of [...el.querySelectorAll("[data-tab]")].map(b => b.dataset.tab)) {
            try {
              button(tab).click();
              await frame();
              w.tabs[tab] = el.innerText.replace(/\s+/g, " ").trim().slice(0, 6000);
            } catch (e) { fail(`tab ${tab}`, e); }
          }
        }
        current = null;
        const out = document.createElement("pre");
        out.id = "tv-result";
        out.textContent = JSON.stringify(report);
        document.body.appendChild(out);
      }
      document.body.dataset.ready = "true";
    })();
    """
  end
end
