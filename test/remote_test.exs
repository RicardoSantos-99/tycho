defmodule Tycho.RemoteTest do
  use ExUnit.Case, async: false

  import Kino.Test

  setup :configure_livebook_bridge

  alias Tycho.{Control, Recorder, Remote}

  setup do
    dir = Path.join(System.tmp_dir!(), "tycho_remote_#{System.unique_integer([:positive])}")
    File.mkdir_p!(dir)
    test = self()

    # Every event that came from elsewhere, to the test process.
    Tycho.listen(:remote_test, fn m, meta ->
      if Map.has_key?(meta, :remote), do: send(test, {:got, m, meta})
    end)

    on_exit(fn ->
      Tycho.stop(:remote_test)
      File.rm_rf!(dir)
    end)

    {:ok, dir: dir}
  end

  defp wait_until(fun, tries \\ 60) do
    cond do
      fun.() -> :ok
      tries == 0 -> flunk("the condition never held")
      true -> Process.sleep(50) && wait_until(fun, tries - 1)
    end
  end

  defp epoch(run, e, extra \\ %{}) do
    params = %{"d1" => %{"kernel" => Nx.iota({2, 3})}, "d2" => %{"kernel" => Nx.tensor([1.0])}}
    Map.merge(%{type: :epoch, epoch: e, run: run, params: params}, extra)
  end

  test "follows a recording as it grows, and controls it through the file", %{dir: dir} do
    path = Path.join(dir, "gpu.tycho")

    # Before the file exists, as when the notebook is opened first.
    tail = Remote.tail(path, as: "laptop", params: false, poll: 30)
    rec = Tycho.record(path, run: "gpu", until: :stop, git: false)

    Tycho.emit(%{}, %{type: :start, run: "gpu", epochs: 3})
    Tycho.emit(%{"loss" => 1.0}, epoch("gpu", 0))

    assert_receive {:got, _, %{type: :start, run: "laptop", remote: ^path}}, 2000
    assert_receive {:got, %{"loss" => 1.0}, %{type: :epoch, params_count: 7} = meta}, 2000
    refute Map.has_key?(meta, :params)

    # Pause pressed here, for the run as named here: through gpu.tycho.control, the
    # recorder applies it where the training runs (the same node in this test).
    Control.reset("gpu")
    Control.request("laptop", :pause)
    wait_until(fn -> Control.status("gpu") == :pause end)
    Control.request("laptop", :resume)
    wait_until(fn -> Control.status("gpu") == :run end)

    # Another run, or a request for another name, does not cross.
    Control.request("elsewhere", :stop)
    Process.sleep(700)
    assert Control.status("gpu") == :run

    assert %{events: 2, runs: ["laptop"], connected: true, source: ^path} = Remote.status(tail)

    # The recorder does not record the events read back on its own node.
    Recorder.stop(rec)
    assert Enum.count(Recorder.read(path)) == 2

    Remote.stop(tail)
    refute Process.alive?(tail)
    Enum.each(["gpu", "laptop", "elsewhere"], &Control.reset/1)
  end

  test "from the last session; a frame still being written waits", %{dir: dir} do
    path = Path.join(dir, "two.tycho")

    for run <- ["old", "new"] do
      rec = Tycho.record(path, run: run, until: :stop, git: false)
      Tycho.emit(%{}, %{type: :start, run: run})
      Tycho.emit(%{"loss" => 0.5}, epoch(run, 0))
      Recorder.stop(rec)
    end

    tail = Remote.tail(path, poll: 30)
    assert_receive {:got, _, %{type: :start, run: "new"}}, 2000
    assert_receive {:got, _, %{type: :epoch, run: "new", params: %{"d1" => _}}}, 2000
    refute_receive {:got, _, %{run: "old"}}, 200

    # Half of a frame: nothing, until the rest arrives.
    data = :erlang.term_to_binary({99, %{"loss" => 0.25}, %{type: :epoch, run: "new", epoch: 1}})
    {first, rest} = String.split_at(data, 5)
    File.write!(path, [<<byte_size(data)::32>>, first], [:append])
    refute_receive {:got, %{"loss" => 0.25}, _}, 200
    File.write!(path, rest, [:append])
    assert_receive {:got, %{"loss" => 0.25}, %{epoch: 1}}, 2000

    Remote.stop(tail)

    # From the end: only what is added from now on.
    tail = Remote.tail(path, from: :end, run: "new", poll: 30)
    refute_receive {:got, _, _}, 200
    Remote.stop(tail)

    # Also when an event is being written right then.
    data = :erlang.term_to_binary({99, %{"loss" => 0.125}, %{type: :epoch, run: "new", epoch: 2}})
    {first, rest} = {binary_part(data, 0, 9), binary_part(data, 9, byte_size(data) - 9)}
    File.write!(path, [<<byte_size(data)::32>>, first], [:append])
    tail = Remote.tail(path, from: :end, run: "new", poll: 30)
    refute_receive {:got, _, _}, 200
    File.write!(path, rest, [:append])
    assert_receive {:got, %{"loss" => 0.125}, %{epoch: 2}}, 2000
    Remote.stop(tail)

    assert_raise ArgumentError, ~r/from: is :last, :start or :end/, fn ->
      Remote.tail(path, from: :middle)
    end

    assert_raise ArgumentError, ~r/unknown option/, fn -> Remote.tail(path, colour: 1) end
  end

  @tag :capture_log
  test "a recording replaced by a shorter one is read again from its start", %{dir: dir} do
    path = Path.join(dir, "again.tycho")
    rec = Tycho.record(path, run: "first", until: :stop, git: false)
    Tycho.emit(%{}, %{type: :start, run: "first"})
    for e <- 0..2, do: Tycho.emit(%{"loss" => 1.0}, epoch("first", e))
    Recorder.stop(rec)

    tail = Remote.tail(path, poll: 30)

    # Each event read carries when it was recorded, for the widgets that measure time.
    assert_receive {:got, _, %{run: "first", type: :epoch, emitted_at: at}}, 2000
    assert is_integer(at) and abs(System.os_time(:millisecond) - at) < 60_000

    File.rm!(path)
    rec = Tycho.record(path, run: "second", until: :stop, git: false)
    Tycho.emit(%{}, %{type: :start, run: "second"})
    Recorder.stop(rec)
    assert_receive {:got, _, %{type: :start, run: "second"}}, 2000

    Remote.stop(tail)
  end

  @tag :capture_log
  test "a recording replaced by a longer one, between two reads, too", %{dir: dir} do
    path = Path.join(dir, "longer.tycho")
    rec = Tycho.record(path, run: "first", until: :stop, git: false)
    Tycho.emit(%{"loss" => 1.0}, epoch("first", 0))
    Recorder.stop(rec)

    # Read once at the start, then only when told to.
    tail = Remote.tail(path, poll: 600_000)
    assert_receive {:got, _, %{run: "first", epoch: 0}}, 2000

    File.rm!(path)
    rec = Tycho.record(path, run: "second", until: :stop, git: false)
    for e <- 0..4, do: Tycho.emit(%{"loss" => 0.5}, epoch("second", e))
    Recorder.stop(rec)

    send(tail, :poll)
    for e <- 0..4, do: assert_receive({:got, _, %{run: "second", epoch: ^e}}, 2000)
    refute_receive {:got, _, %{run: "first"}}, 100
    Remote.stop(tail)
  end

  test "odd requests are refused with what was expected", %{dir: dir} do
    path = Path.join(dir, "notes.tycho")
    File.write!(path, "not a recording")
    File.write!(Path.join(dir, "other.tycho"), "")

    for {args, message} <- [
          {[nil], ~r/takes the path of a recording/},
          {[dir], ~r/is a folder/},
          {[path], ~r/is not a recording of Tycho/},
          {[Path.join(dir, "*.tycho")], ~r/matches 2 files/},
          {[Path.join(dir, "new.tycho"), [poll: 0]], ~r/poll: is how often to read/},
          {[Path.join(dir, "new.tycho"), [poll: 1.5]], ~r/poll: is how often to read/},
          {[Path.join(dir, "new.tycho"), [run: 3]], ~r/run: is the name of a run/},
          {[Path.join(dir, "new.tycho"), [as: 3]], ~r/as: is the name of a run/},
          {[Path.join(dir, "new.tycho"), [params: "no"]], ~r/params: is true, false or a list/}
        ] do
      assert_raise ArgumentError, message, fn -> apply(Remote, :tail, args) end
    end

    for {args, message} <- [
          {[nil], ~r/takes a node's name/},
          {[3], ~r/takes a node's name/},
          {[node()], ~r/is this node/},
          {[:"x@127.0.0.1", [cookie: 3]], ~r/cookie: is an atom or a string/},
          {[:"x@127.0.0.1", [recording: 3]], ~r/recording: is the path of a recording/},
          {[:"x@127.0.0.1", [poll: -1]], ~r/poll: is how often to read/}
        ] do
      assert_raise ArgumentError, message, fn -> apply(Remote, :follow, args) end
    end

    dead = spawn(fn -> :ok end)
    Process.sleep(10)
    assert Remote.status(dead) == nil
  end

  test "without the weights, a checkpoint comes without its state", %{dir: dir} do
    path = Path.join(dir, "ckpt.tycho")
    rec = Tycho.record(path, run: "ck", until: :stop, git: false)
    tail = Remote.tail(path, poll: 30, id: :ckpt, params: false, as: "ck here")
    here = Path.join(dir, "here.tycho")
    copy = Tycho.record(here, run: "ck here", until: :stop, git: false)

    Tycho.emit(%{}, %{type: :start, run: "ck"})
    state = %{model_state: %{"dense" => %{"kernel" => Nx.tensor([1.0])}}}

    Tycho.emit(%{}, %{
      type: :checkpoint,
      run: "ck",
      epoch: 0,
      reason: :best,
      checkpoint: %{epoch: 0, step_state: state}
    })

    assert_receive {:got, _, %{type: :checkpoint, run: "ck here"} = meta}, 2000
    refute Map.has_key?(meta, :checkpoint)
    assert meta.reason == :best

    Remote.stop(tail)
    Recorder.stop(copy)
    Recorder.stop(rec)

    # The follower's recording has the event, not a checkpoint to load.
    assert Tycho.Checkpoint.list(here) == []
    assert [%{epoch: 0}] = Tycho.Checkpoint.list(path)
  end

  test "requests reach only the runs followed; a bad request is passed over", %{dir: dir} do
    path = Path.join(dir, "only.tycho")
    control = path <> ".control"
    rec = Tycho.record(path, run: "far", until: :stop, git: false)
    tail = Remote.tail(path, poll: 30, id: :only)
    Tycho.emit(%{}, %{type: :start, run: "far"})
    assert_receive {:got, _, %{type: :start, run: "far"}}, 2000

    # A frame the recorder cannot read, then a good one: the good one still applies.
    # (Written here directly: on one node, Control.request/2 applies it here at once.)
    File.write!(control, [<<2::32>>, <<131, 255>>], [:append])
    Control.reset("far")
    Recorder.append_control(path, "far", :pause)
    wait_until(fn -> Control.status("far") == :pause end)

    # A request as TrainViz (Tycho's name before) wrote it.
    old = :erlang.term_to_binary({:train_viz_control, "far", :resume})
    File.write!(control, [<<byte_size(old)::32>>, old], [:append])
    wait_until(fn -> Control.status("far") == :run end)

    # A run of this node, never seen in the file, then the run followed: the follower
    # handles them in order, so once the second is written the first would be there.
    Control.request("near", :pause)
    Control.request("far", :resume)
    wait_until(fn -> match?({[_, _, _, _], _}, Recorder.read_frames(control, 0)) end)
    {[_, _, _, last], _} = Recorder.read_frames(control, 0)
    assert :erlang.binary_to_term(last) == {:tycho_control, "far", :resume}

    assert %{runs: ["far"]} = Remote.status(:only)
    assert Remote.status(:nothing) == nil

    Remote.stop(:only)
    refute Process.alive?(tail)
    Recorder.stop(rec)
    Enum.each(["far", "near"], &Control.reset/1)
  end

  test "a backlog read at once keeps the training's pace in Progress", %{dir: dir} do
    path = Path.join(dir, "paced.tycho")
    rec = Tycho.record(path, run: "paced", until: :stop, git: false)
    Tycho.emit(%{}, %{type: :start, run: "paced", epochs: 10})

    for e <- 0..2 do
      Process.sleep(300)
      Tycho.emit(%{"loss" => 1.0}, %{type: :epoch, epoch: e, run: "paced"})
    end

    Recorder.stop(rec)

    widget = Tycho.Kino.Progress.new(run: "paced", id: :remote_progress)
    tail = Remote.tail(path, poll: 30)
    assert_receive {:got, _, %{type: :epoch, epoch: 2}}, 2000
    Process.sleep(100)

    # Read in a few milliseconds, recorded over about 900: elapsed and the time per epoch
    # are the training's.
    %{elapsed: elapsed, eta: eta} = connect(widget)
    assert elapsed >= 850
    assert_in_delta eta, 7 * 300, 600

    Remote.stop(tail)
    Tycho.stop(:remote_progress)
  end

  test "a node that is not there" do
    assert_raise ArgumentError, ~r/could not connect|not distributed/, fn ->
      Remote.follow(:"nobody@127.0.0.1")
    end
  end

  describe "another node" do
    @describetag :distributed
    @describetag :capture_log

    setup %{dir: dir} do
      {:ok, peer, node} =
        :peer.start_link(%{
          name: :peer.random_name(~c"tycho_gpu"),
          host: ~c"127.0.0.1",
          longnames: true,
          args: [~c"-setcookie", Atom.to_charlist(Node.get_cookie())]
        })

      :ok = :erpc.call(node, :code, :add_paths, [:code.get_path()])
      {:ok, _} = :erpc.call(node, Application, :ensure_all_started, [:tycho])
      on_exit(fn -> catch_exit(:peer.stop(peer)) end)
      {:ok, node: node, path: Path.join(dir, "node.tycho")}
    end

    test "live events, some layers, control, a dropped forwarder", %{node: node} do
      cookie = Atom.to_string(Node.get_cookie())
      follower = Remote.follow(node, run: "gpu", params: ["d1"], id: :node_test, cookie: cookie)
      label = to_string(node)

      :erpc.call(node, Tycho, :emit, [%{"loss" => 0.5}, epoch("gpu", 0)])
      :erpc.call(node, Tycho, :emit, [%{"loss" => 9.0}, epoch("other", 0)])

      assert_receive {:got, %{"loss" => 0.5}, %{run: "gpu", params: params, remote: ^label}},
                     2000

      assert Map.keys(params) == ["d1"]
      refute_receive {:got, %{"loss" => 9.0}, _}, 200

      # Pause and Stop reach the training's node.
      Control.request("gpu", :pause)
      wait_until(fn -> :erpc.call(node, Control, :status, ["gpu"]) == :pause end)
      Control.request("gpu", :resume)
      wait_until(fn -> :erpc.call(node, Control, :status, ["gpu"]) == :run end)

      # The forwarder over there dies: the follower starts another one.
      %{forwarder: forwarder} = :sys.get_state(follower)
      Process.exit(forwarder, :kill)
      wait_until(fn -> not Remote.status(follower).connected end)
      wait_until(fn -> Remote.status(follower).connected end, 100)
      :erpc.call(node, Tycho, :emit, [%{"loss" => 0.25}, epoch("gpu", 1)])
      assert_receive {:got, %{"loss" => 0.25}, _}, 2000

      # Stopping here removes the listener over there.
      Remote.stop(:node_test)

      wait_until(fn ->
        handlers = :erpc.call(node, :telemetry, :list_handlers, [Tycho.event()])
        not Enum.any?(handlers, &match?(%{id: {Remote, :forward, _}}, &1))
      end)

      Control.reset("gpu")
    end

    test "a recording on the node, under another name here", %{node: node, path: path} do
      rec = :erpc.call(node, Recorder, :start, [path, [run: "big", until: :stop, git: false]])
      :erpc.call(node, Tycho, :emit, [%{}, %{type: :start, run: "big"}])
      :erpc.call(node, Tycho, :emit, [%{"loss" => 2.0}, epoch("big", 0)])

      # Opened after the start: the history comes too, without the weights.
      follower = Remote.follow(node, recording: path, as: "big (gpu)", poll: 30)
      assert_receive {:got, _, %{type: :start, run: "big (gpu)"}}, 2000
      assert_receive {:got, %{"loss" => 2.0}, %{params_count: 7} = meta}, 2000
      refute Map.has_key?(meta, :params)

      # The forwarder dies: the next one goes on from the offset, and the events still
      # carry when they were recorded.
      %{forwarder: forwarder} = :sys.get_state(follower)
      Process.exit(forwarder, :kill)
      wait_until(fn -> Remote.status(follower).connected end, 100)
      :erpc.call(node, Tycho, :emit, [%{"loss" => 1.5}, epoch("big", 1)])
      assert_receive {:got, %{"loss" => 1.5}, %{emitted_at: at}}, 4000
      assert abs(System.os_time(:millisecond) - at) < 60_000
      refute_receive {:got, %{"loss" => 2.0}, _}, 200

      Control.request("big (gpu)", :stop)
      wait_until(fn -> :erpc.call(node, Control, :status, ["big"]) == :stop end)
      :erpc.call(node, Control, :reset, ["big"])

      # A request made while the node cannot be reached waits for it, and the log says so.
      %{forwarder: forwarder} = :sys.get_state(follower)
      Process.exit(forwarder, :kill)
      wait_until(fn -> not Remote.status(follower).connected end)

      log =
        ExUnit.CaptureLog.capture_log(fn ->
          Control.request("big (gpu)", :pause)
          Process.sleep(100)
        end)

      assert log =~ "cannot be reached: :pause for \"big (gpu)\" is sent when it is back"
      assert :erpc.call(node, Control, :status, ["big"]) == :run
      wait_until(fn -> :erpc.call(node, Control, :status, ["big"]) == :pause end, 100)

      Remote.stop(follower)
      :erpc.call(node, Recorder, :stop, [rec])
    end
  end
end
