defmodule Tycho.ReportServerTest do
  use ExUnit.Case, async: false

  import ExUnit.CaptureIO

  alias Tycho.{CLI, Recorder, Report}

  @moduletag :tmp_dir

  defp record(path, name, epochs, planned \\ 3) do
    recorder = Tycho.record(path, run: name)
    Tycho.emit(%{}, %{type: :start, run: name, epochs: planned})
    for e <- 0..(epochs - 1), do: epoch(name, e)
    if epochs == planned, do: Tycho.emit(%{}, %{type: :done, run: name, status: :completed})
    Process.sleep(30)
    recorder
  end

  defp epoch(name, e) do
    loss = 1 / (e + 1)

    Tycho.emit(%{"loss" => loss, "validation_loss" => loss + 0.1}, %{
      type: :epoch,
      run: name,
      epoch: e
    })
  end

  defp serve(path, opts \\ []) do
    %{url: url, pid: pid} = Report.serve(path, [port: 0] ++ opts)
    on_exit(fn -> if Process.alive?(pid), do: GenServer.stop(pid) end)
    "http://localhost:" <> port = url
    {String.to_integer(port), pid}
  end

  defp ask(port, method, target, headers \\ []) do
    {:ok, socket} = :gen_tcp.connect({127, 0, 0, 1}, port, [:binary, active: false])
    headers = Keyword.merge([host: "localhost:#{port}"], headers)
    lines = for {k, v} <- headers, do: "#{k}: #{v}\r\n"
    :ok = :gen_tcp.send(socket, ["#{method} #{target} HTTP/1.1\r\n", lines, "\r\n"])
    answer = receive_all(socket, "")
    [head, body] = String.split(answer, "\r\n\r\n", parts: 2)
    ["HTTP/1.1", status | _] = String.split(head)
    {String.to_integer(status), body}
  end

  defp receive_all(socket, seen) do
    case :gen_tcp.recv(socket, 0, 10_000) do
      {:ok, data} -> receive_all(socket, seen <> data)
      {:error, :closed} -> seen
    end
  end

  defp state(port) do
    {200, body} = ask(port, "GET", "/state")
    body |> :json.decode(:ok, %{null: nil}) |> elem(0)
  end

  defp until(port, done, left \\ 150) do
    state = state(port)

    cond do
      done.(state) -> state
      left == 0 -> flunk("still #{inspect(state)}")
      true -> Process.sleep(100) && until(port, done, left - 1)
    end
  end

  test "a page follows a training, from before its recording is there", %{tmp_dir: dir} do
    path = Path.join(dir, "adam.tycho")
    {port, _} = serve(path)
    assert %{"version" => 0, "error" => nil} = state(port)
    assert {404, _} = ask(port, "GET", "/report")
    assert {200, page} = ask(port, "GET", "/")
    assert page =~ "<iframe" or page =~ "createElement(\"iframe\")"

    recorder = record(path, "adam", 1)
    seen = until(port, &(&1["epoch"] == 1))
    assert %{"name" => "adam", "status" => "running", "epochs" => 3} = seen
    assert {200, html} = ask(port, "GET", "/report?v=1")
    assert html =~ "Tycho report" and html =~ "adam"

    epoch("adam", 1)
    epoch("adam", 2)
    Tycho.emit(%{}, %{type: :done, run: "adam", status: :completed})
    last = until(port, &(&1["status"] == "completed"))
    assert last["epoch"] == 3 and last["version"] > seen["version"]
    Recorder.stop(recorder)
  end

  test "a recording that stopped growing a moment ago is of a training that goes on",
       %{tmp_dir: dir} do
    # As another process leaves it: with no end, and no recorder here.
    path = Path.join(dir, "other.tycho")
    recorder = record(path, "other", 2)
    copy = Path.join(dir, "copy.tycho")
    File.cp!(path, copy)
    Recorder.stop(recorder)

    {port, _} = serve(copy)
    assert %{"status" => "running"} = until(port, &(&1["version"] > 0))

    File.touch!(copy, System.os_time(:second) - 3600)
    {port, _} = serve(copy)
    assert %{"status" => "interrupted"} = until(port, &(&1["version"] > 0))
    assert {409, "It is not training."} = ask(port, "POST", "/pause", "x-tycho": "1")
  end

  test "a training killed while it was paused is over, as its recording says", %{tmp_dir: dir} do
    path = Path.join(dir, "killed.tycho")

    pid =
      spawn(fn ->
        Recorder.begin({path, [git: false]}, "killed", %{})
        Tycho.emit(%{}, %{type: :start, run: "killed", epochs: 3})
        epoch("killed", 0)
        Tycho.emit(%{}, %{type: :change, change: :pause, run: "killed", epoch: 1, step: 1})
        Process.sleep(:infinity)
      end)

    {port, _} = serve(path)
    assert %{"status" => "running"} = until(port, &(&1["order"] == "pause"))
    Process.exit(pid, :kill)
    assert %{"order" => nil} = until(port, &(&1["status"] == "interrupted"))
  end

  test "Pause, Resume and Stop go to the control file, asked by the page only", %{tmp_dir: dir} do
    path = Path.join(dir, "sgd.tycho")
    recorder = record(path, "sgd", 1)
    copy = Path.join(dir, "copy.tycho")
    File.cp!(path, copy)
    Recorder.stop(recorder)
    {port, _} = serve(copy)
    until(port, &(&1["status"] == "running"))

    # Another site's page: no header, or a name of its own for this address.
    assert {405, _} = ask(port, "POST", "/stop")
    assert {405, _} = ask(port, "OPTIONS", "/stop", "x-tycho": "1")
    assert {403, _} = ask(port, "POST", "/stop", "x-tycho": "1", host: "evil.example:#{port}")
    assert {403, _} = ask(port, "GET", "/report", host: "evil.example")
    refute File.exists?(copy <> ".control")

    assert {200, _} = ask(port, "POST", "/pause", "x-tycho": "1")
    assert %{"order" => "pause"} = state(port)
    assert {200, _} = ask(port, "POST", "/resume", "x-tycho": "1")
    assert %{"order" => nil} = state(port)
    assert {200, _} = ask(port, "POST", "/stop", "x-tycho": "1")
    assert %{"order" => "stop"} = state(port)

    sent =
      for <<size::32, frame::binary-size(size) <- File.read!(copy <> ".control")>>,
        do: :erlang.binary_to_term(frame)

    assert sent == for(a <- [:pause, :resume, :stop], do: {:tycho_control, "sgd", a})
  end

  test "a pause asked elsewhere, and its end, as the recording says them", %{tmp_dir: dir} do
    path = Path.join(dir, "elsewhere.tycho")
    recorder = record(path, "elsewhere", 1)
    {port, _} = serve(path)
    until(port, &(&1["status"] == "running"))
    assert %{"order" => nil} = state(port)
    say = &Tycho.emit(%{}, %{type: :change, change: &1, run: "elsewhere", epoch: 0, step: 1})
    say.(:pause)
    until(port, &(&1["order"] == "pause"))
    say.(:resume)
    until(port, &(&1["order"] == nil))
    Recorder.stop(recorder)
    # Its changes are those of the training: a pause is none.
    assert [%{paused: false, has: has}] = Tycho.Runs.list(path)
    refute :changes in has
  end

  test "the learning rate, of a training that lets it be changed", %{tmp_dir: dir} do
    path = Path.join(dir, "adam.tycho")
    recorder = record(path, "adam", 1)
    {port, _} = serve(path)
    assert %{"learning_rate" => nil} = until(port, &(&1["status"] == "running"))
    assert {409, "Its learning rate" <> _} = ask(port, "POST", "/rate?0.5", "x-tycho": "1")

    Tycho.emit(%{}, %{type: :start, run: "adam", epochs: 3, learning_rate: 0.01})
    epoch("adam", 0)
    until(port, &(&1["learning_rate"] == 0.01))
    assert {405, _} = ask(port, "POST", "/rate?0.5")
    assert {405, _} = ask(port, "POST", "/rate?1000", "x-tycho": "1")
    assert {200, _} = ask(port, "POST", "/rate?0.5", "x-tycho": "1")
    assert {200, _} = ask(port, "POST", "/rate?0.1", "x-tycho": "1")
    assert %{"rate" => 0.05, "learning_rate" => 0.01} = state(port)

    assert [{:learning_rate_by, 0.5}, {:learning_rate_by, 0.1}] =
             for(
               <<size::32, frame::binary-size(size) <- File.read!(path <> ".control")>>,
               do: :erlang.binary_to_term(frame)
             )
             |> Enum.map(fn {:tycho_control, "adam", {:change, id, change}} when is_binary(id) ->
               change
             end)

    # The first of the two, and then the other.
    Tycho.emit(%{}, %{type: :change, run: "adam", change: :learning_rate, value: 0.005})
    assert_in_delta until(port, &(&1["learning_rate"] == 0.005))["rate"], 0.1, 1.0e-9
    Tycho.emit(%{}, %{type: :change, run: "adam", change: :learning_rate, value: 0.0005})
    assert until(port, &(&1["learning_rate"] == 0.0005))["rate"] == nil
    Recorder.stop(recorder)
    assert [%{learning_rate: 0.0005}] = Tycho.Runs.list(dir)
  end

  test "of a folder, the newest, and the next one when it starts", %{tmp_dir: dir} do
    a = record(Path.join(dir, "a.tycho"), "first", 3)
    Recorder.stop(a)
    {port, _} = serve(dir)
    assert %{"name" => "first", "status" => "completed"} = until(port, &(&1["version"] > 0))
    b = record(Path.join(dir, "b.tycho"), "second", 1)
    assert %{"status" => "running"} = until(port, &(&1["name"] == "second"))

    # The first one is written to again: the one that trains keeps its place.
    File.touch!(Path.join(dir, "a.tycho"), System.os_time(:second) + 5)
    Process.sleep(1200)
    assert %{"name" => "second"} = state(port)
    Recorder.stop(b)
  end

  test "what cannot be read, or asked for", %{tmp_dir: dir} do
    path = Path.join(dir, "no.tycho")
    File.write!(path, "not a recording")
    {port, _} = serve(path)
    assert %{"error" => error, "version" => 0} = until(port, &(&1["error"] != nil))
    assert error =~ "no.tycho"

    assert_raise ArgumentError, ~r/unknown analysis/, fn -> Report.serve(dir, analyses: [:x]) end
    assert_raise ArgumentError, ~r/port: is a number/, fn -> Report.serve(dir, port: "80") end
    assert_raise ArgumentError, ~r/cannot use port/, fn -> Report.serve(dir, port: port) end
    assert_raise ArgumentError, ~r/takes the path/, fn -> Report.serve(nil) end
  end

  describe "from a shell" do
    test "report, diagnose and runs", %{tmp_dir: dir} do
      path = Path.join(dir, "adam.tycho")
      path |> record("adam", 3) |> Recorder.stop()
      Path.join(dir, "sgd.tycho") |> record("sgd", 1) |> Recorder.stop()
      out = Path.join(dir, "out/adam.html")

      said = capture_io(fn -> assert CLI.run(["report", path, "--out", out]) == :ok end)
      assert said =~ "Wrote #{out} (adam, completed)"
      assert File.read!(out) =~ "Tycho report"

      said = capture_io(fn -> assert CLI.run(["diagnose", dir, "--run", "adam"]) == :ok end)
      assert said =~ "adam · completed · epoch 3/3"
      assert said =~ "validation_loss 0.4333"

      said = capture_io(fn -> assert CLI.run(["runs", dir]) == :ok end)
      assert [head, _, _] = String.split(said, "\n", trim: true)
      assert head =~ ~r/^run +status +epochs +took +best/
      assert said =~ ~r/adam +completed +3\/3 .* validation_loss 0.4333 \(epoch 3\)/
      assert said =~ ~r/sgd +stopped +1\/3/
    end

    test "what is wrong is said, with how it is used" do
      assert capture_io(fn -> assert CLI.run([]) == :ok end) =~ "tycho watch PATH"
      assert capture_io(fn -> assert CLI.run(["watch", "--help"]) == :ok end) =~ "--port N"
      assert {:error, "Unknown command: wach" <> _} = CLI.run(["wach"])
      assert {:error, "tycho watch needs a recording" <> _} = CLI.run(["watch"])
      assert {:error, "tycho report does not take --port" <> _} = CLI.run(~w(report a --port 1))
      assert {:error, "--port cannot be \"x\"" <> _} = CLI.run(~w(watch a --port x))
      assert {:error, "Unknown option" <> _} = CLI.run(~w(watch a --prot 1))
      assert {:error, "nothing.tycho does not exist."} = CLI.run(["report", "nothing.tycho"])
      assert {:error, "tycho report takes one path" <> _} = CLI.run(~w(report a b))
    end

    test "a long word, and a text in lines", %{tmp_dir: dir} do
      path = Path.join(dir, "nan.tycho")
      recorder = Tycho.record(path, run: "nan")
      Tycho.emit(%{}, %{type: :start, run: "nan", epochs: 2})
      Tycho.emit(%{"loss" => :nan}, %{type: :epoch, run: "nan", epoch: 0})
      Process.sleep(30)
      Recorder.stop(recorder)
      said = capture_io(fn -> assert CLI.run(["diagnose", path]) == :ok end)
      assert said =~ "[critical] "
      assert said =~ "  → "
      for line <- String.split(said, "\n"), do: assert(String.length(line) <= 92)
    end
  end
end
