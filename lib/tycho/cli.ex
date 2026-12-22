defmodule Tycho.CLI do
  @moduledoc """
  The recordings of trainings, from a shell: with no notebook, and no project either.

      tycho watch runs                  # follow the training in the browser, as it trains
      tycho report runs/adam.tycho      # its report, in one HTML file
      tycho diagnose runs/adam.tycho    # what was found in it, as text
      tycho runs runs                   # the trainings recorded in a folder

  There are three ways to have it:

    * in a Mix project that depends on Tycho, `mix tycho watch runs`;
    * where the trainings are in Python, `pip install tycho-ml` brings the command `tycho`
      (`python -m tycho` too). It needs Elixir installed, and the first time it fetches this
      library from Hex;
    * in a script, `Tycho.CLI.main(System.argv())`.

  A path is a recording, or a folder: of a folder, `watch`, `report` and `diagnose` take its
  newest training.

  Options:
    * `--run NAME`: the training of that name, when a file holds several (`runs`: those whose name
      has it);
    * `--open`: open the page or the report in the browser (`watch`, `report`);
    * `--port N`: of `watch` (default: the first free one from 4040);
    * `--out FILE`: of `report` (default: the recording's name with `.html`, in the current folder).

  `diagnose` ends with status 0 whatever it finds; an error, such as a file that is not there,
  ends with 1.
  """

  alias Tycho.{Report, Runs, Terminal}

  @switches [run: :string, open: :boolean, port: :integer, out: :string, help: :boolean]
  @takes %{
    "watch" => [:run, :open, :port],
    "report" => [:run, :open, :out],
    "diagnose" => [:run],
    "runs" => [:run]
  }

  @usage """
  tycho watch PATH      follow a training in the browser, as it trains
  tycho report PATH     write its report, in one HTML file
  tycho diagnose PATH   what was found in it
  tycho runs FOLDER     the trainings recorded in a folder

  PATH is a recording (.tycho), or a folder: then its newest training.

    --run NAME   the training of that name, when a file holds several
    --open       open the page in the browser (watch, report)
    --port N     of watch (default: the first free one from 4040)
    --out FILE   of report (default: the recording's name, in this folder)
  """

  @width 92

  @doc "Runs the command given as a list of arguments. Ends the system with status 1 on an error."
  def main(argv) do
    case run(argv) do
      :ok -> :ok
      :serving -> Process.sleep(:infinity)
      {:error, message} -> halt(message)
    end
  end

  defp halt(message) do
    IO.puts(:stderr, message)
    System.halt(1)
  end

  @doc false
  def run(argv) do
    {opts, args, wrong} = OptionParser.parse(argv, strict: @switches, aliases: [h: :help])

    case {args, wrong} do
      {_, [{switch, nil} | _]} ->
        {:error, "Unknown option, or one that needs a value: #{switch}\n\n#{@usage}"}

      {_, [{switch, value} | _]} ->
        {:error, "#{switch} cannot be #{inspect(value)}.\n\n#{@usage}"}

      _ when args == [] or args == ["help"] ->
        puts(@usage)

      _ ->
        if opts[:help], do: puts(@usage), else: command(args, Keyword.delete(opts, :help))
    end
  rescue
    e in [ArgumentError, File.Error, RuntimeError] -> {:error, Exception.message(e)}
  end

  defp command([name | rest], opts) when is_map_key(@takes, name) do
    extra = Keyword.keys(opts) -- @takes[name]

    case {rest, extra} do
      {_, [option | _]} -> {:error, "tycho #{name} does not take --#{option}.\n\n#{@usage}"}
      {[path], []} -> do_command(name, path, opts)
      {[], []} when name == "runs" -> do_command(name, ".", opts)
      {[], []} -> {:error, "tycho #{name} needs a recording, or a folder of them.\n\n#{@usage}"}
      _ -> {:error, "tycho #{name} takes one path, got: #{Enum.join(rest, " ")}"}
    end
  end

  defp command([name | _], _opts), do: {:error, "Unknown command: #{name}\n\n#{@usage}"}

  defp do_command("watch", path, opts) do
    {open, opts} = Keyword.pop(opts, :open)
    %{url: url} = Report.serve(path, opts)

    unless File.exists?(path), do: puts("#{path} is not there yet: the page waits for it.")
    puts("Watching #{path} at #{url} (Ctrl+C stops it)")
    if open, do: open(url)
    :serving
  end

  defp do_command("report", path, opts) do
    run = pick!(path, opts)
    out = opts[:out] || (run.path |> Path.basename() |> Path.rootname()) <> ".html"
    Report.write(run, out)
    puts("Wrote #{out} (#{name(run)}, #{run.status})")
    if opts[:open], do: open(Path.expand(out))
    :ok
  end

  defp do_command("diagnose", path, opts) do
    run = pick!(path, opts)
    diagnosis = Tycho.diagnose(run)

    metrics =
      for {k, v} <- Enum.sort(run.metrics), do: "#{k} #{Terminal.num(v)}"

    [
      [:bright, name(run), :reset, " · ", about(run)],
      if(metrics != [], do: Enum.join(metrics, " · ")),
      "",
      diagnosis.headline
      | Enum.flat_map(Enum.filter(diagnosis.findings, & &1.active), &finding/1)
    ]
    |> Enum.filter(& &1)
    |> Enum.each(&puts/1)
  end

  defp do_command("runs", path, opts) do
    case Runs.list(path, if(opts[:run], do: [name: opts[:run]], else: [])) do
      [] ->
        puts("No recordings in #{path}.")

      runs ->
        rows = for r <- runs, do: row(r)
        table([["run", "status", "epochs", "took", "best", "started", "file"] | rows])
    end
  end

  @colors %{"critical" => :red, "warning" => :yellow, "info" => :blue, "good" => :green}

  defp finding(f) do
    at = if f.epoch, do: " (epoch #{f.epoch + 1})", else: ""

    [
      "",
      [@colors[f.level], "[#{f.level}] ", :reset, :bright, f.title, :reset, at]
      | wrap(f.detail, "  ") ++ wrap(f[:hint], "  → ")
    ]
  end

  # A text in lines, the ones after the first under its start.
  defp wrap(nil, _), do: []

  defp wrap(text, first) do
    room = @width - String.length(first)

    lines =
      text
      |> String.split(~r/\s+/, trim: true)
      |> Enum.reduce([], fn
        word, [] ->
          [word]

        word, [line | done] ->
          if String.length(line) + 1 + String.length(word) <= room,
            do: [line <> " " <> word | done],
            else: [word, line | done]
      end)
      |> Enum.reverse()

    margin = String.duplicate(" ", String.length(first))
    for {line, i} <- Enum.with_index(lines), do: if(i == 0, do: first, else: margin) <> line
  end

  defp about(run) do
    [
      to_string(run.status),
      epochs(run) && "epoch #{epochs(run)}",
      run.duration_ms && "took #{Terminal.duration(run.duration_ms)}"
    ]
    |> Enum.filter(& &1)
    |> Enum.join(" · ")
  end

  defp epochs(run) do
    case {List.last(run.history), run.epochs_planned} do
      {nil, _} -> nil
      {%{epoch: e}, nil} -> to_string(e + 1)
      {%{epoch: e}, planned} -> "#{e + 1}/#{planned}"
    end
  end

  defp row(run) do
    [
      name(run),
      to_string(run.status),
      epochs(run) || "",
      if(run.duration_ms, do: Terminal.duration(run.duration_ms), else: ""),
      best(run),
      if(run.started_at, do: started(run.started_at), else: ""),
      Path.relative_to_cwd(run.path)
    ]
  end

  # Of the validation, when there is one.
  defp best(run) do
    key =
      Enum.find(["validation_loss", "loss"], &is_map_key(run.best, &1)) ||
        run.best |> Map.keys() |> Enum.sort() |> List.first()

    case run.best[key] do
      nil -> ""
      {value, epoch} -> "#{key} #{Terminal.num(value)} (epoch #{epoch + 1})"
    end
  end

  # In the clock of this machine.
  defp started(at) do
    {{y, m, d}, {h, min, _}} =
      at |> DateTime.to_unix() |> :calendar.system_time_to_local_time(:second)

    :io_lib.format("~4..0b-~2..0b-~2..0b ~2..0b:~2..0b", [y, m, d, h, min]) |> to_string()
  end

  defp table([head | _] = rows) do
    widths = for i <- 0..(length(head) - 1), do: rows |> Enum.map(&length_at(&1, i)) |> Enum.max()

    for row <- rows do
      row
      |> Enum.zip(widths)
      |> Enum.map_join("  ", fn {cell, w} -> String.pad_trailing(cell, w) end)
      |> String.trim_trailing()
      |> puts()
    end

    :ok
  end

  defp length_at(row, i), do: row |> Enum.at(i) |> String.length()

  # The newest training of a folder, or of the file: the one asked for, by its name.
  defp pick!(path, opts) do
    if File.dir?(path) do
      runs = Runs.list(path)
      name = opts[:run]

      Enum.find(runs, &(name == nil or to_string(&1.name) == name)) ||
        raise ArgumentError,
              if(name,
                do: "No training named #{name} in #{path}.",
                else: "No recordings in #{path}."
              )
    else
      unless File.exists?(path), do: raise(ArgumentError, "#{path} does not exist.")
      Report.resolve(path, opts[:run])
    end
  end

  defp name(run), do: to_string(run.name || "run")

  defp open(target) do
    found =
      case :os.type() do
        {:unix, :darwin} -> {"open", [target]}
        {:unix, _} -> {"xdg-open", [target]}
        _ -> {"cmd", ["/c", "start", "", target]}
      end

    {command, args} = found

    if System.find_executable(command),
      do: System.cmd(command, args, stderr_to_stdout: true),
      else: puts("Open #{target}")
  end

  defp puts(text) when is_binary(text), do: IO.puts(text)
  defp puts(ansi), do: ansi |> IO.ANSI.format() |> IO.puts()
end
