defmodule Tycho.DiagnosisTest do
  use ExUnit.Case, async: false

  alias Tycho.Diagnosis

  @moduletag :tmp_dir

  defp epoch(state, e, loss, run \\ "d"),
    do: Diagnosis.observe(state, %{"loss" => loss}, %{type: :epoch, epoch: e, run: run})

  defp self_pid, do: :persistent_term.get({__MODULE__, :test})

  setup do
    :persistent_term.put({__MODULE__, :test}, self())
    :ok
  end

  defp reported(source, findings, opts),
    do: Map.merge(%{type: :findings, source: source, findings: findings}, Map.new(opts))

  test "gathers the health checks and what the analyses report, most serious first" do
    state = Diagnosis.new()
    assert Diagnosis.summary(state).headline == "Nothing found yet."

    state =
      Diagnosis.observe(
        state,
        %{},
        reported(
          "calibration",
          [
            %{id: "overconfident", level: "warning", title: "Overconfident", detail: "a"},
            %{id: "temperature", level: :info, title: "Temperature", detail: "b"}
          ],
          epoch: 3,
          key: :one
        )
      )

    state = Enum.reduce(0..3, state, &epoch(&2, &1, 1.0 / (&1 + 1)))
    state = Diagnosis.observe(state, %{"loss" => :nan}, %{type: :step, step: 9, epoch: 4})

    [first, second, third] = Diagnosis.findings(state)

    assert %{source: "health", id: "nan", level: "critical", epoch: 4, active: true} = first
    assert first.widget == Tycho.Kino.Health and first.hint
    assert %{source: "calibration", id: "overconfident", level: "warning", epoch: 3} = second
    assert second.widget == Tycho.Kino.Calibration
    assert %{id: "temperature", level: "info"} = third

    summary = Diagnosis.summary(state)
    assert summary.counts == %{"critical" => 1, "warning" => 1, "info" => 1, "good" => 0}
    assert summary.headline =~ ~r/^1 critical problem and 1 warning\. First: /
    assert summary.epoch == 3

    # A source that reports again replaces only its own; another key stays apart.
    state =
      state
      |> Diagnosis.observe(%{}, reported("calibration", [], key: :one))
      |> Diagnosis.observe(
        %{},
        reported("calibration", [%{"id" => "calibrated", "level" => "good", "title" => "Fine"}],
          key: :two,
          epoch: 4
        )
      )
      |> Diagnosis.observe(%{}, reported("data", [%{id: "dup", level: "info", title: "Dup"}], []))

    ids = state |> Diagnosis.findings() |> Enum.map(& &1.id)
    assert ids == ["nan", "dup", "calibrated"]

    # A new training starts over, but keeps what was reported before any epoch.
    state = Diagnosis.observe(state, %{}, %{type: :start})
    assert state |> Diagnosis.findings() |> Enum.map(& &1.id) == ["dup"]
    assert Diagnosis.summary(state).headline == "Nothing serious found (1 note)."
  end

  test "a headline of nothing serious says when nobody looked at the answers" do
    trained =
      Diagnosis.new()
      |> Diagnosis.observe(%{}, reported("data", [%{id: "dup", level: "info", title: "Dup"}], []))
      |> Diagnosis.observe(%{loss: 0.5, validation_loss: 0.6}, %{type: :epoch, epoch: 0})

    assert Diagnosis.summary(trained).headline ==
             "Nothing serious found in how it trained (1 note); its answers were not looked at."

    # An analysis of the answers that found nothing still looked at them.
    seen = Diagnosis.observe(trained, %{}, reported("regression", [], epoch: 0))
    assert Diagnosis.summary(seen).headline == "Nothing serious found (1 note)."
  end

  test "a headline of nothing found says when overfitting could not be seen" do
    trained = Diagnosis.observe(Diagnosis.new(), %{loss: 0.5}, %{type: :epoch, epoch: 0})

    assert Diagnosis.summary(trained).headline ==
             "Nothing found; its answers were not looked at, nor was overfitting (no validation loss)."

    seen = Diagnosis.observe(trained, %{}, reported("regression", [], epoch: 0))

    assert Diagnosis.summary(seen).headline ==
             "Nothing found; overfitting was not looked for (no validation loss)."
  end

  test "a run that compiles with EXLA is not told to" do
    timing = %{steps: 100, compute: 1.0, data: 0.01, overhead: 0.01, seconds: 1.02}

    hint = fn start ->
      Diagnosis.new()
      |> Diagnosis.observe(%{}, Map.put(start, :type, :start))
      |> Diagnosis.observe(%{"loss" => 1.0}, %{type: :epoch, epoch: 0, timing: timing})
      |> Diagnosis.findings()
      |> Enum.find(&(&1.id == "compute"))
      |> Map.fetch!(:hint)
    end

    assert hint.(%{}) =~ "EXLA" and hint.(%{compiler: "Nx.Defn.Evaluator"}) =~ "EXLA"
    refute hint.(%{compiler: "EXLA"}) =~ "EXLA"
  end

  test "the same finding from two reporters of a source is listed once" do
    finding = %{id: "underconfident", level: "info", title: "Underconfident", detail: "same"}

    state =
      Diagnosis.new()
      |> Diagnosis.observe(%{}, reported("calibration", [finding], key: :overall, epoch: 2))
      |> Diagnosis.observe(%{}, reported("calibration", [finding], key: :by_class, epoch: 2))

    assert [%{id: "underconfident"}] = Diagnosis.findings(state)
    assert Diagnosis.summary(state).counts["info"] == 1

    other = %{finding | detail: "for class 1"}

    state =
      Diagnosis.observe(state, %{}, reported("calibration", [other], key: :by_class, epoch: 2))

    assert length(Diagnosis.findings(state)) == 2
  end

  test "a recording waits a moment for the findings reported after its last epoch",
       %{tmp_dir: dir} do
    path = Path.join(dir, "late.tycho")
    Tycho.record(path, run: "late")
    Tycho.emit(%{}, %{type: :start, run: "late", epochs: 1})
    f = fn e -> [%{id: "x", level: "warning", title: "As of #{e}", detail: ""}] end
    Diagnosis.report(:slices, f.(0), run: "late", epoch: 0)
    Tycho.emit(%{}, %{type: :done, run: "late", status: :completed, epoch: 1})

    # A widget measures in its own process: its last epoch comes after the end.
    Process.sleep(300)
    Diagnosis.report(:slices, f.(1), run: "late", epoch: 1)
    Tycho.emit(%{}, %{type: :epoch, epoch: 2, run: "late"})
    Process.sleep(2_500)

    assert [%{title: "As of 1", epoch: 1}] = Tycho.diagnose(path).findings
    assert [%{status: :completed, epochs: 0}] = Tycho.Runs.read(path)
  end

  test "takes what it can of findings of one's own, and says what it cannot" do
    odd = [
      "text",
      nil,
      [id: "kw"],
      %{id: 1, level: :critical, title: 42, detail: %{a: 1}, hint: {:x}},
      %{}
    ]

    s = Diagnosis.summary(Diagnosis.observe(Diagnosis.new(), %{}, reported("x", odd, [])))

    assert [
             %{id: "1", level: "critical", title: "42", detail: "%{a: 1}", hint: "{:x}"},
             %{id: "finding", level: "info", title: "", detail: "", hint: nil}
           ] = s.findings

    assert_raise ArgumentError, ~r/takes a list of findings/, fn ->
      Diagnosis.report(:data, nil)
    end

    assert_raise ArgumentError, ~r/takes a list of findings/, fn ->
      Diagnosis.report(:data, ["leak"])
    end

    assert_raise ArgumentError, ~r/named by its id/, fn -> Diagnosis.act(%{1 => :stop}) end
    assert_raise ArgumentError, ~r/map a finding's id/, fn -> Diagnosis.act(nil) end

    # loss: nil is the default name.
    s =
      Diagnosis.new(loss: nil)
      |> Diagnosis.observe(%{"loss" => 1.0}, %{type: :step, step: 1, epoch: 0})

    assert s.health.loss == "loss"
  end

  test "an action that fails is said, and the others still act" do
    import ExUnit.CaptureLog
    me = self()

    log =
      capture_log(fn ->
        pid =
          Diagnosis.act(
            %{
              "a" => [fn _ -> raise "boom" end, fn f -> send(me, {:acted, f.id}) end],
              "b" => fn f -> send(me, {:acted, f.id}) end
            },
            id: :failing_action
          )

        # An event no finding can be read from does not take it down either.
        Tycho.emit(%{}, reported("x", ["text"], run: "q"))
        Tycho.emit(%{}, reported("x", [%{id: "a", level: "warning"}], run: "q"))
        assert_receive {:acted, "a"}, 1_000
        Tycho.emit(%{}, reported("y", [%{id: "b", level: "warning"}], run: "q"))
        assert_receive {:acted, "b"}, 1_000
        assert Process.alive?(pid)
        Tycho.stop(:failing_action)
      end)

    assert log =~ ~s(the action) and log =~ "boom"
  end

  test "a break keeps one checkpoint, with :checkpoint next to it or not" do
    run = "break_once"
    id = {:break_once, make_ref()}

    Tycho.listen(id, fn _, meta ->
      case meta do
        %{type: :checkpoint} -> send(self_pid(), {:checkpoint, meta.epoch, meta.reason})
        %{type: :change, change: :break} -> Tycho.Control.request(run, :resume)
        _ -> :ok
      end
    end)

    Diagnosis.act(%{"x" => [:break, :checkpoint]}, run: run, id: {:act, id})
    x = Nx.iota({20, 2}, type: :f32)
    data = Enum.zip(Nx.to_batched(x, 10), Nx.to_batched(Nx.broadcast(0.5, {20, 1}), 10))

    Axon.input("x", shape: {nil, 2})
    |> Axon.dense(1)
    |> Axon.Loop.trainer(:mean_squared_error, :sgd, log: 0, seed: 0)
    |> Axon.Loop.handle_event(:epoch_completed, fn state ->
      if state.epoch == 1,
        do: Diagnosis.report(:mine, [%{id: "x", level: "warning"}], run: run, wait: true)

      {:continue, state}
    end)
    |> Tycho.Axon.attach(run: run)
    |> Axon.Loop.run(data, Axon.ModelState.empty(), epochs: 3)

    Tycho.stop(id)
    Tycho.stop({:act, id})
    assert_receive {:checkpoint, 1, "x"}, 1_000
    refute_receive {:checkpoint, _, _}, 300
  end

  test "a recorded run keeps what was reported during it", %{tmp_dir: dir} do
    path = Path.join(dir, "d.tycho")
    Tycho.record(path, run: "rec")
    Tycho.emit(%{}, %{type: :start, run: "rec", epochs: 3})

    Tycho.Diagnosis.report(:data, [%{id: "leak", level: :warning, title: "Leak", detail: "x"}],
      run: "rec"
    )

    for e <- 0..2 do
      Tycho.emit(%{"loss" => 1.0 / (e + 1)}, %{type: :epoch, epoch: e, run: "rec"})

      Tycho.Diagnosis.report(
        :slices,
        [%{id: "concentrated", level: "info", title: "Where #{e}", detail: "", extra: :dropped}],
        run: "rec",
        epoch: e
      )
    end

    Tycho.emit(%{}, %{type: :done, run: "rec", status: :completed, epoch: 2})
    Process.sleep(50)

    [run] = Tycho.Runs.list(dir)
    assert :findings in run.has
    assert :diagnosis in Tycho.Run.analyses(run)

    summary = Tycho.diagnose(path)

    assert [%{source: "data", id: "leak"}, %{source: "slices", title: "Where 2", epoch: 2}] =
             summary.findings

    assert summary.headline == "1 warning. First: Leak."
    assert Tycho.diagnose(run).findings == summary.findings

    assert_raise ArgumentError, ~r/unknown option/, fn -> Tycho.diagnose(path, foo: 1) end

    assert_raise ArgumentError, ~r/unknown option/, fn ->
      Diagnosis.report(:x, [], epochs: 1)
    end
  end

  test "the terminal prints what the analyses report" do
    {:ok, device} = StringIO.open("")
    {:ok, _} = Tycho.Terminal.start(device: device, color: false, progress: false, id: :dt)
    Tycho.emit(%{}, %{type: :start, run: "t", epochs: 2})
    Tycho.emit(%{"loss" => 1.0}, %{type: :epoch, epoch: 0, run: "t"})

    Tycho.Diagnosis.report(
      :calibration,
      [
        %{
          id: "overconfident",
          level: "warning",
          title: "Overconfident",
          detail: "80% right, 95% sure",
          hint: "try T"
        }
      ],
      run: "t",
      epoch: 0
    )

    Tycho.Diagnosis.report(:calibration, [%{id: "calibrated", level: "good", title: "Fine"}],
      run: "t",
      epoch: 1
    )

    Tycho.emit(%{"loss" => 0.5}, %{type: :epoch, epoch: 1, run: "t"})
    Tycho.Terminal.stop(:dt)
    {_, out} = StringIO.contents(device)

    assert out =~ "⚠ warning · calibration, epoch 1 · Overconfident"
    assert out =~ "80% right, 95% sure" and out =~ "try T"
    refute out =~ "Fine"
  end
end

defmodule Tycho.Kino.DiagnosisTest do
  use ExUnit.Case, async: false

  alias Tycho.Diagnosis

  import Kino.Test

  setup :configure_livebook_bridge

  test "shows every finding as they come" do
    widget = Tycho.Kino.Diagnosis.new(run: "kd", id: :diagnosis_widget)
    data = connect(widget)
    assert data.headline == "Nothing found yet." and data.findings == [] and data.run == "kd"

    Tycho.emit(%{"loss" => 1.0}, %{type: :epoch, epoch: 0, run: "kd"})
    Tycho.emit(%{"loss" => :nan}, %{type: :step, step: 5, epoch: 1, run: "kd"})

    Tycho.Diagnosis.report(:slices, [%{id: "even", level: "good", title: "No group"}],
      run: "kd",
      epoch: 1
    )

    Tycho.Diagnosis.report(:slices, [%{id: "x", level: "warning", title: "Other run"}],
      run: "elsewhere"
    )

    assert_broadcast_event(widget, "update", %{findings: [_ | _]}, 2000)
    Process.sleep(400)

    data = connect(widget)

    assert [%{source: "health", id: "nan", widget: "Tycho.Kino.Health"}, %{source: "slices"}] =
             data.findings

    assert data.counts["critical"] == 1 and data.counts["good"] == 1 and data.epoch == 0
    Tycho.stop(:diagnosis_widget)
  end

  test "says that the images a training sends are scrambled" do
    widget = Tycho.Kino.Diagnosis.new(run: "images", id: :diagnosis_images)
    down = Nx.iota({20, 12, 16, 3}, axis: 1) |> Nx.divide(5) |> Nx.sin()
    images = down |> Nx.add(Nx.iota({20, 12, 16, 3}, axis: 2) |> Nx.divide(4) |> Nx.cos())
    # Python sends them with the channels last, whatever they were.
    scrambled = images |> Nx.reshape({20, 3, 12, 16}) |> Nx.transpose(axes: [0, 2, 3, 1])

    send = fn x ->
      Tycho.emit(%{}, %{type: :start, run: "images", language: "python"})

      Tycho.emit(%{}, %{
        type: :predictions,
        run: "images",
        epoch: 0,
        language: "python",
        predictions: %{
          inputs: %{
            shape: Tuple.to_list(Nx.shape(x)),
            type: "f32",
            data: x |> Nx.as_type(:f32) |> Nx.to_binary()
          }
        }
      })

      Process.sleep(400)
      connect(widget).findings
    end

    assert send.(images) == []
    assert [%{id: "channels", level: "critical", source: "inputs"} = f] = send.(scrambled)
    assert f.widget == "Tycho.Kino.Examples" and f.epoch == 0
    assert f.hint =~ "x.reshape(-1, h, w, 3), and then .transpose(0, 3, 1, 2)"
    assert send.(images) == []
    Tycho.stop(:diagnosis_images)
  end

  defp said(widget), do: for(f <- connect(widget).findings, do: f.title)

  defp check(title, opts),
    do: Diagnosis.report(:data, [%{id: "leak", level: "warning", title: title}], opts)

  test "what is reported before a training stays when it starts" do
    widget = Tycho.Kino.Diagnosis.new(run: "ahead", id: :diagnosis_ahead)
    check("Leak", run: "ahead")
    assert said(widget) == ["Leak"]

    Tycho.emit(%{}, %{type: :start, run: "ahead", epochs: 2})
    Tycho.emit(%{"loss" => :nan}, %{type: :epoch, epoch: 0, run: "ahead"})
    Diagnosis.report(:slices, [%{id: "x", level: "info", title: "Where"}], run: "ahead", epoch: 0)
    assert "Leak" in said(widget) and "Where" in said(widget) and length(said(widget)) > 2
    Tycho.emit(%{}, %{type: :done, run: "ahead", status: :completed})

    # The training's cell run again: the check of the data stays, the epochs' findings go.
    Tycho.emit(%{}, %{type: :start, run: "ahead", epochs: 2})
    assert said(widget) == ["Leak"]
    Tycho.stop(:diagnosis_ahead)
  end

  test "each training gets the check of its own data" do
    widget = Tycho.Kino.Diagnosis.new(id: :diagnosis_ahead)
    check("Of a", run: "a")
    Tycho.emit(%{}, %{type: :start, run: "a", epochs: 1})
    # While "a" trains, or after it: of the next one, and shown when that starts.
    check("Of b", run: "b")
    assert said(widget) == ["Of a"]
    Tycho.emit(%{}, %{type: :done, run: "a", status: :completed})
    check("Of b, again", run: "b")
    assert said(widget) == ["Of a"]

    Tycho.emit(%{}, %{type: :start, run: "b", epochs: 1})
    assert said(widget) == ["Of b, again"]

    # Of no training in particular.
    Diagnosis.report(:mine, [%{id: "n", level: "info", title: "Note"}])
    assert said(widget) == ["Of b, again", "Note"]
    Tycho.stop(:diagnosis_ahead)
  end
end
