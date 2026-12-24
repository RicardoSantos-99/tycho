defmodule Tycho.Report.Server do
  @moduledoc false
  # The report of a training as a page that follows it (`Tycho.Report.serve/2`): a small HTTP
  # server on this machine only, with four answers:
  #
  #   /        the page: a bar with where the training is, and the report under it, in a frame.
  #   /state   what the bar says, and the version of the report.
  #   /report  the report itself, the very one that Tycho.Report.write/3 writes.
  #   /pause, /resume, /stop, /rate?0.5 (POST)  asked of the training, through
  #            `<recording>.control`; the last one, its learning rate times 0.5.
  #
  # The report is written again when the recording grew and a page is there to show it, in a
  # process of its own, and at most a twentieth of the time goes to it: the training may be on this
  # machine. The page draws the new one behind the old one and then puts it
  # in front, where the reader was; once they have touched something in it, only when asked.
  use GenServer
  require Logger

  alias Tycho.{Recorder, Report, Runs}

  @tick 500
  # Between two reports, in ms, and how many times what the last one took.
  @every 2_000
  @share 20
  # When the recording has been still for this long (s), the training may have ended: its last
  # report waits less.
  @still 2
  @share_still 4
  # A page that is open and in sight asks every second: without one for this long (ms), nothing
  # is written.
  @looking 5_000
  # A training in another process does not say that it goes on: its recording grows. Silent for
  # this long (ms), it is taken for interrupted.
  @silent 600_000

  # A recording that grows this long (s) after a pause was asked is of a training that somebody
  # else resumed.
  @resumed 5

  @ports 4040..4059

  # What the page can multiply the learning rate by.
  @rates %{"/rate?0.1" => 0.1, "/rate?0.5" => 0.5, "/rate?2" => 2, "/rate?10" => 10}

  @keys ~w(port run title analyses smoothing max_points)a

  def start(path, opts) do
    who = "Tycho.Report.serve/2"
    Tycho.Args.options!(opts, @keys, who)

    unless is_binary(path) and path != "",
      do:
        raise(
          ArgumentError,
          "#{who} takes the path of a recording or of a folder of them, got: #{inspect(path)}"
        )

    {port, report} = Keyword.pop(opts, :port)
    # What is wrong in the options is said here, and not by a page that never comes.
    :ok = Report.check!(report)
    socket = listen!(port, who)

    case GenServer.start(__MODULE__, {path, report, socket}) do
      {:ok, pid} ->
        :ok = :gen_tcp.controlling_process(socket, pid)
        GenServer.call(pid, :go)
        {:ok, number} = :inet.port(socket)
        %{pid: pid, url: "http://localhost:#{number}"}

      {:error, reason} ->
        raise "#{who} could not start: #{inspect(reason)}"
    end
  end

  # The first free one of a few, or the one asked for.
  defp listen!(nil, who) do
    Enum.find_value(@ports, fn port ->
      case listen(port) do
        {:ok, socket} -> socket
        {:error, _} -> nil
      end
    end) || listen!(0, who)
  end

  defp listen!(port, who) when is_integer(port) and port in 0..65_535 do
    case listen(port) do
      {:ok, socket} ->
        socket

      {:error, reason} ->
        raise ArgumentError,
              "#{who} cannot use port #{port}: #{:inet.format_error(reason)} (without port:, it " <>
                "takes a free one)"
    end
  end

  defp listen!(port, who),
    do: raise(ArgumentError, "#{who}: port: is a number up to 65535, got: #{inspect(port)}")

  # Only this machine reaches it. From another, an SSH tunnel does.
  defp listen(port) do
    :gen_tcp.listen(port, [
      :binary,
      ip: {127, 0, 0, 1},
      packet: :http_bin,
      active: false,
      reuseaddr: true,
      backlog: 64
    ])
  end

  @impl true
  def init({path, opts, socket}) do
    {:ok, tasks} = Task.Supervisor.start_link()

    {:ok,
     %{
       path: path,
       opts: opts,
       socket: socket,
       tasks: tasks,
       file: nil,
       known: nil,
       built: nil,
       task: nil,
       # When the last report was done, and how long it took.
       done: nil,
       asked: nil,
       version: 0,
       html: nil,
       run: nil,
       error: nil,
       # What was asked of the training: {action, when}, and by which name the file knows it.
       order: nil,
       name: nil,
       # The learning rate asked for, until the recording says that it changed: {times, before}.
       rate: nil
     }}
  end

  @impl true
  def handle_call(:go, _from, s) do
    server = self()
    socket = s.socket
    spawn_link(fn -> accept(socket, server) end)
    send(self(), :tick)
    {:reply, :ok, s}
  end

  def handle_call(:html, _from, s), do: {:reply, s.html, s}

  def handle_call({:state, looking}, _from, s) do
    ago = with {_, _, at, _} <- s.built, do: max(0, System.os_time(:second) - at)
    run = s.run || %{}

    {:reply,
     Map.merge(run, %{
       order: s.order && elem(s.order, 0),
       rate: s.rate && elem(s.rate, 0),
       version: s.version,
       path: s.path,
       ago: ago,
       error: s.error
     }), if(looking, do: %{s | asked: now()}, else: s)}
  end

  def handle_call({:order, action}, _from, %{run: %{status: "running"}} = s) do
    Recorder.append_control(s.file, s.name, action)
    order = if action != :resume, do: {action, System.os_time(:second)}
    {:reply, :ok, %{s | order: order}}
  rescue
    e in File.Error -> {:reply, {:error, Exception.message(e)}, s}
  end

  def handle_call(
        {:rate, times},
        _from,
        %{run: %{status: "running", learning_rate: lr}} = s
      )
      when is_number(lr) do
    change = {:change, :crypto.strong_rand_bytes(8), {:learning_rate_by, times}}
    Recorder.append_control(s.file, s.name, change)
    # Another one, asked before the first was seen: of the two.
    {asked, before} = s.rate || {1, lr}
    {:reply, :ok, %{s | rate: {asked * times, before}}}
  rescue
    e in File.Error -> {:reply, {:error, Exception.message(e)}, s}
  end

  def handle_call({:rate, _}, _from, %{run: %{status: "running"}} = s),
    do: {:reply, {:error, "Its learning rate cannot be changed."}, s}

  def handle_call({asked, _}, _from, s) when asked in [:order, :rate],
    do: {:reply, {:error, "It is not training."}, s}

  @impl true
  def handle_info(:tick, s) do
    Process.send_after(self(), :tick, @tick)
    {:noreply, s |> look() |> build()}
  end

  # The report written, or what went wrong, by the process that wrote it.
  def handle_info({ref, {took, result}}, %{task: %{ref: ref}} = s) do
    Process.demonitor(ref, [:flush])
    s = %{s | task: nil, done: {now(), took}}

    case result do
      {:ok, html, run, name} ->
        on = run.status == "running" and same?(run, s.run)

        {:noreply,
         %{
           s
           | html: html,
             run: run,
             name: name,
             version: s.version + 1,
             error: nil,
             order: if(on, do: held(s.order, run.paused)),
             rate: if(on, do: asked(s.rate, run.learning_rate))
         }}

      # A recording that has nothing in it yet is no error: the page waits.
      {:error, message} ->
        {:noreply, %{s | error: message}}
    end
  end

  def handle_info({:DOWN, ref, _, _, reason}, %{task: %{ref: ref}} = s) do
    Logger.error("Tycho.Report.serve/2: the report could not be written: #{inspect(reason)}")
    {:noreply, %{s | task: nil, done: {now(), 0}, error: "The report could not be written."}}
  end

  def handle_info(_, s), do: {:noreply, s}

  # Done, in part, or still waiting.
  defp asked({times, before}, lr) when is_number(lr) and lr != before do
    left = times * before / lr
    if abs(left - 1) > 0.01, do: {left, lr}
  end

  defp asked(rate, _lr), do: rate

  # Paused by somebody else: the recording says so, and says when it goes on.
  defp held(nil, true), do: {:pause, :told}
  defp held({:pause, :told}, false), do: nil
  defp held(order, _paused), do: order

  defp same?(run, before),
    do: before == nil or {run.file, run.name} == {before.file, before.name}

  # Which recording: the one given, or of a folder the newest. While it trains, another one
  # that grows as well does not take its place, or two trainings at a time would take turns; one
  # that was not there before does.
  defp look(s) do
    files = files(s.path)
    known = MapSet.new(Map.keys(files))
    new = if s.known, do: Map.drop(files, MapSet.to_list(s.known)), else: files
    current = files[s.file]

    file =
      cond do
        new != %{} -> newest(new)
        current == nil -> newest(files)
        s.run && s.run.status == "running" -> s.file
        true -> newest(files)
      end

    if file == s.file,
      do: %{s | known: known},
      else: %{s | known: known, file: file, done: nil, error: nil}
  end

  defp files(path) do
    paths = if File.dir?(path), do: Runs.files(path), else: [path]

    for p <- paths,
        {:ok, %{type: :regular, size: size, mtime: at}} <- [File.stat(p, time: :posix)],
        size > 0,
        into: %{},
        do: {p, {size, at}}
  end

  defp newest(files) when files == %{}, do: nil
  defp newest(files), do: files |> Enum.max_by(fn {p, {_, at}} -> {at, p} end) |> elem(0)

  defp build(%{task: nil, file: file} = s) when is_binary(file) do
    with true <- wanted?(s),
         {:ok, %{size: size, mtime: at}} <- File.stat(file, time: :posix),
         true <- due?(s.done, System.os_time(:second) - at),
         s = resumed(s, at),
         live = s.order != nil or System.os_time(:second) - at < div(@silent, 1000),
         key = {file, size, at, live},
         true <- key != s.built do
      opts = s.opts
      task = Task.Supervisor.async_nolink(s.tasks, fn -> write(file, opts, live) end)
      %{s | built: key, task: task}
    else
      _ -> s
    end
  end

  defp build(s), do: s

  defp due?(nil, _), do: true

  defp due?({at, took}, still) do
    share = if still >= @still, do: @share_still, else: @share
    now() - at >= max(@every, share * took)
  end

  defp resumed(%{order: {:pause, asked}} = s, at)
       when is_integer(asked) and at > asked + @resumed,
       do: %{s | order: nil}

  defp resumed(s, _at), do: s

  # The first is there before the page is.
  defp wanted?(%{version: 0}), do: true
  defp wanted?(%{asked: at}), do: at != nil and now() - at < @looking

  defp write(file, opts, live) do
    {took, result} =
      :timer.tc(fn ->
        try do
          run = file |> Report.resolve(opts[:run]) |> going(live)
          {:ok, Report.html(run, Keyword.delete(opts, :run)), brief(run), run.name}
        rescue
          e -> {:error, Exception.message(e)}
        end
      end)

    {div(took, 1000), result}
  end

  # A recording without an end, that was written to a moment ago, is of a training that goes on.
  # One whose recorder saw the training's process go has its end.
  defp going(%{status: :interrupted} = run, true),
    do: if(List.last(run.parts).over, do: run, else: %{run | status: :running})

  defp going(run, _), do: run

  defp brief(run) do
    last = List.last(run.history)

    %{
      name: to_string(run.name || "run"),
      file: Path.basename(run.path),
      status: to_string(run.status),
      epoch: last && last.epoch + 1,
      epochs: run.epochs_planned,
      learning_rate: run.learning_rate,
      paused: run.paused
    }
  end

  defp now, do: System.monotonic_time(:millisecond)

  # The server

  defp accept(socket, server) do
    case :gen_tcp.accept(socket) do
      {:ok, client} ->
        pid =
          spawn(fn ->
            receive do
              :yours -> serve(client, server)
            end
          end)

        with :ok <- :gen_tcp.controlling_process(client, pid), do: send(pid, :yours)
        accept(socket, server)

      {:error, :closed} ->
        :ok

      {:error, _} ->
        Process.sleep(50)
        accept(socket, server)
    end
  end

  defp serve(client, server) do
    with {:ok, {:http_request, method, target, _}} <- :gen_tcp.recv(client, 0, 10_000),
         {:ok, headers} <- headers(client, %{}, 100) do
      {status, type, body} = answer(method, target, headers, server)
      head = if method == :HEAD, do: "", else: body

      :gen_tcp.send(client, [
        "HTTP/1.1 #{status}\r\ncontent-type: #{type}; charset=utf-8\r\n",
        "content-length: #{IO.iodata_length(body)}\r\ncache-control: no-store\r\n",
        "x-content-type-options: nosniff\r\nx-frame-options: SAMEORIGIN\r\n",
        "connection: close\r\n\r\n",
        head
      ])
    end

    :gen_tcp.close(client)
  catch
    # The server stopped in the middle of an answer.
    :exit, _ -> :gen_tcp.close(client)
  end

  defp headers(_client, _seen, 0), do: :error

  defp headers(client, seen, left) do
    case :gen_tcp.recv(client, 0, 10_000) do
      {:ok, {:http_header, _, name, _, value}} ->
        headers(client, Map.put(seen, name |> to_string() |> String.downcase(), value), left - 1)

      {:ok, :http_eoh} ->
        {:ok, seen}

      _ ->
        :error
    end
  end

  # A page of another site that has its own name point here is not answered: the recordings
  # are of whoever sits at this machine. Nor can it ask anything of the training: a browser
  # lets no other site send this header without asking here first, which is refused.
  defp answer(method, {:abs_path, target}, headers, server) do
    cond do
      not local?(headers["host"]) ->
        {"403 Forbidden", "text/plain", "Only for localhost."}

      method in [:GET, :HEAD] ->
        page(target, server)

      method == :POST and headers["x-tycho"] == "1" and
          target in ["/pause", "/resume", "/stop"] ->
        "/" <> action = target
        order(server, {:order, String.to_existing_atom(action)})

      method == :POST and headers["x-tycho"] == "1" and is_map_key(@rates, target) ->
        order(server, {:rate, @rates[target]})

      true ->
        {"405 Method Not Allowed", "text/plain", "Only GET."}
    end
  end

  defp answer(_, _, _, _), do: {"400 Bad Request", "text/plain", "Only a path."}

  defp order(server, asked) do
    case GenServer.call(server, asked) do
      :ok -> {"200 OK", "text/plain", "Asked."}
      {:error, message} -> {"409 Conflict", "text/plain", message}
    end
  end

  defp local?(nil), do: false

  defp local?(host),
    do: Regex.replace(~r/:\d+$/, host, "") in ["localhost", "127.0.0.1", "[::1]"]

  defp page("/", _server), do: {"200 OK", "text/html", frame()}

  defp page("/state" <> query, server) when query in ["", "?away"] do
    state = GenServer.call(server, {:state, query == ""})
    {"200 OK", "application/json", Tycho.JSON.encode(state)}
  end

  defp page("/report" <> _version, server) do
    case GenServer.call(server, :html) do
      nil -> {"404 Not Found", "text/plain", "Nothing yet."}
      html -> {"200 OK", "text/html", html}
    end
  end

  defp page(_, _server), do: {"404 Not Found", "text/plain", "Not found."}

  defp frame do
    ~S"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>Tycho</title>
    <link rel="icon" href="data:,">
    <style>
      body { margin: 0; background: #fff; color: #191919; font: 13px/1.45 Inter, system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }
      header { position: fixed; inset: 0 0 auto 0; height: 36px; box-sizing: border-box; padding: 0 16px; display: flex; gap: 8px; align-items: center; border-bottom: 1px solid #e3e3e6; white-space: nowrap; overflow: hidden; }
      header .dot { flex: none; width: 8px; height: 8px; border-radius: 50%; background: #949494; }
      header .muted { color: #666; overflow: hidden; text-overflow: ellipsis; }
      header button, header select { flex: none; font: inherit; color: #191919; background: #fff; border: 1px solid #d2d2d7; border-radius: 6px; padding: 2px 10px; cursor: pointer; }
      header select { padding: 2px 4px; }
      header button:hover, header select:hover { background: #f7f7f8; }
      header .new { color: #fff; background: #257de0; border-color: #257de0; }
      header .new:hover { background: #1f6cc4; }
      header .sure { color: #fff; background: #c42b2c; border-color: #c42b2c; }
      header .sure:hover { background: #a82324; }
      header .gap { flex: 1; }
      header [hidden] { display: none; }
      iframe { position: fixed; inset: 36px 0 0 0; width: 100%; height: calc(100% - 36px); border: 0; background: #fff; }
      iframe.next { visibility: hidden; }
      main { padding: 80px 24px; text-align: center; color: #666; }
    </style>
    </head>
    <body>
    <header><span class="dot"></span><b></b><span class="muted" role="status"></span><span class="gap"></span><button class="new" hidden></button><select class="rate" aria-label="Learning rate" title="Change the learning rate of the training, from its next step on" hidden></select><button class="pause" hidden>Pause</button><button class="stop" hidden>Stop</button></header>
    <main></main>
    <script>
    (() => {
      const $ = s => document.querySelector(s);
      const wait = ms => new Promise(r => setTimeout(r, ms));
      let shown = 0, frame = null, touched = false, last = null;
      const COLOR = { running: "#257de0", completed: "#2e8540", failed: "#c42b2c", interrupted: "#c77700" };
      const time = s => (s < 60 ? `${s} s` : s < 3600 ? `${Math.floor(s / 60)} min` : `${Math.floor(s / 3600)} h`);

      function bar(s) {
        const on = s && s.status === "running";
        $(".dot").style.background = (s && COLOR[s.status]) || "#949494";
        $("b").textContent = (s && s.name) || "Tycho";
        const epoch = s && s.epoch ? `epoch ${s.epoch}${s.epochs ? ` of ${s.epochs}` : ""}` : null;
        $(".muted").textContent = !s
          ? "The server stopped: this is the last report it gave."
          : [on && s.order ? (s.order === "pause" ? "paused" : "stopping") : s.status, epoch, on && s.order !== "stop" && s.ago !== null && s.ago > 9 && `nothing new for ${time(s.ago)}`, s.version && s.error].filter(Boolean).join(" · ");
        document.title = s && s.name ? `${on && s.epoch ? `${s.epoch}${s.epochs ? `/${s.epochs}` : ""} ` : ""}${s.name} · Tycho` : "Tycho";
        const later = !!s && touched && s.version !== shown;
        $(".new").hidden = !later;
        if (later) $(".new").textContent = `Show ${epoch || "what is new"}`;
        rates(on && s.order !== "stop" ? s : null);
        $(".pause").hidden = $(".stop").hidden = !on || s.order === "stop";
        $(".pause").textContent = on && s.order === "pause" ? "Resume" : "Pause";
        $("main").textContent = shown ? "" : !s ? "" : s.error || `Waiting for ${s.path} to be written...`;
      }

      // The learning rate it has, and by how much to change it. Untouched while it is open.
      const TIMES = { 0.1: "÷ 10", 0.5: "÷ 2", 2: "× 2", 10: "× 10" };
      const digits = x => (x === 0 ? "0" : Math.abs(x) >= 1e-3 && Math.abs(x) < 1e4 ? String(+x.toPrecision(3)) : x.toExponential(2).replace(/\.?0+e/, "e"));
      let rate = null;
      function rates(s) {
        const el = $(".rate"), lr = s && s.learning_rate;
        el.hidden = typeof lr !== "number";
        if (el.hidden) { rate = null; return; }
        const now = `learning rate ${digits(lr)}${s.rate ? ` → ${digits(lr * s.rate)}...` : ""}`;
        if (now === rate) return;
        rate = now;
        el.replaceChildren(new Option(now, ""), ...["0.1", "0.5", "2", "10"].map(t => new Option(`${TIMES[t]}: ${digits(lr * (s.rate || 1) * t)}`, t)));
      }

      // Where the reader is: the part of the report at the top of the window, and how far into it.
      const parts = doc => [...doc.querySelectorAll("body > .tv-widget, body > section")];
      function place(doc) {
        const at = parts(doc).filter(el => el.getBoundingClientRect().top <= 1).pop();
        return at ? [at.id, -at.getBoundingClientRect().top] : null;
      }
      function go(win, where, y) {
        const el = where && parts(win.document).find(el => el.id === where[0]);
        win.scrollTo(0, el ? el.getBoundingClientRect().top + win.scrollY + where[1] : y);
      }

      async function show(version) {
        const next = document.createElement("iframe");
        next.className = "next";
        next.title = "Report";
        next.src = `/report?v=${version}`;
        document.body.appendChild(next);
        await new Promise(r => next.addEventListener("load", r, { once: true }));
        const win = next.contentWindow, doc = win.document;
        // It says when all of it is drawn.
        for (let i = 0; i < 200 && doc.body.dataset.ready !== "true"; i++) await wait(50);
        // Touched while the new one was drawn: it waits for the button.
        if (doc.body.dataset.ready !== "true" || (frame && touched)) { next.remove(); return; }
        if (frame) {
          const old = frame.contentWindow;
          go(win, place(old.document), old.scrollY);
          frame.remove();
        }
        next.className = "";
        frame = next;
        shown = version;
        // A tab, an epoch, a box: what the reader set would be lost with a new report. The
        // links to its parts are not that.
        const touch = e => { if (!(e.target.closest && e.target.closest("a")) && inside(doc, e.target)) { touched = true; bar(last); } };
        for (const type of ["click", "input", "change"]) doc.addEventListener(type, touch, true);
      }
      const inside = (doc, el) => !!(el.closest && el.closest("button, input, select, canvas, svg, summary, [data-tab], [role=button], td, th"));

      $(".new").addEventListener("click", () => { touched = false; $(".new").hidden = true; });

      const ask = async action => {
        const r = await fetch(`/${action}`, { method: "POST", headers: { "x-tycho": "1" } }).catch(() => null);
        if (last && r && r.ok) bar((last = { ...last, order: action === "resume" ? null : action }));
      };
      $(".pause").addEventListener("click", () => ask(last && last.order === "pause" ? "resume" : "pause"));
      $(".rate").addEventListener("change", async e => {
        const by = e.target.value;
        e.target.value = "";
        if (!by) return;
        const r = await fetch(`/rate?${by}`, { method: "POST", headers: { "x-tycho": "1" } }).catch(() => null);
        if (last && r && r.ok) bar((last = { ...last, rate: (last.rate || 1) * by }));
      });
      // It cannot be undone: the second press, within some seconds, is the one that stops.
      let sure = null;
      const unsure = () => { clearTimeout(sure); sure = null; $(".stop").className = "stop"; $(".stop").textContent = "Stop"; };
      $(".stop").addEventListener("click", () => {
        if (sure) { unsure(); ask("stop"); return; }
        $(".stop").className = "stop sure";
        $(".stop").textContent = "Stop the training?";
        sure = setTimeout(unsure, 4000);
      });

      (async () => {
        for (;;) {
          let s = null;
          // Out of sight, it asks for no new report.
          try { s = await (await fetch(document.hidden ? "/state?away" : "/state")).json(); } catch (e) { /* it stopped */ }
          last = s;
          if (s && s.version && s.version !== shown && !touched) await show(s.version);
          bar(last);
          await wait(touched ? 300 : 1000);
        }
      })();
    })();
    </script>
    </body>
    </html>
    """
  end
end
