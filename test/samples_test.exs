defmodule Tycho.SamplesTest do
  use ExUnit.Case, async: false

  import Kino.Test

  alias Tycho.Kino.Samples

  setup :configure_livebook_bridge

  test "shows each kind of result" do
    assert %{kind: "text", items: ["hi"]} = Samples.show("hi")
    assert %{kind: "text", items: ["a", "b"]} = Samples.show(["a", "b"])

    assert %{kind: "rows", right: 1, scored: 2, rows: [r1, r2]} =
             Samples.show([{"1+1", "2", "2"}, {"2+2", "5", "4"}])

    assert r1 == %{input: "1+1", output: "2", expected: "2", ok: true}
    assert r2.ok == false

    assert %{kind: "rows", right: nil, rows: [%{input: nil, output: "x"}]} =
             Samples.show([%{output: "x"}])

    assert %{kind: "images", images: %{w: 4, h: 3, data: [_, _]}} =
             Samples.show(Nx.iota({2, 3, 4}))

    assert %{kind: "images", images: %{w: 2, h: 2}} = Samples.show(Nx.iota({3, 4}), {2, 2})

    # What a generator that diverged gives.
    assert_raise ArgumentError, ~r/pixels of these images are not all numbers/, fn ->
      Samples.show(Nx.broadcast(Nx.tensor(:nan, type: :f32), {2, 3, 4}))
    end

    assert %{kind: "text", items: [t]} = Samples.show(%{a: 1})
    assert t =~ "a: 1"
  end

  test "runs the function at the start and after each epoch, with the weights" do
    me = self()

    widget =
      Samples.new(
        fn state, epoch ->
          send(me, {:called, state, epoch})
          "epoch #{inspect(epoch)}"
        end,
        id: :samples_test
      )

    assert %{entries: [], busy: false} = connect(widget)

    params = %{"dense" => %{"kernel" => Nx.tensor([[1.0]])}}
    Tycho.emit(%{}, %{type: :start, epoch: 0, params: params})
    assert_receive {:called, %Axon.ModelState{data: ^params}, nil}, 2000

    assert_broadcast_event(
      widget,
      "entry",
      %{entry: %{epoch: nil, kind: "text", items: ["epoch nil"]}, keys: [1]},
      2000
    )

    Tycho.emit(%{}, %{type: :epoch, epoch: 0, params: params})
    assert_broadcast_event(widget, "entry", %{entry: %{epoch: 0, items: ["epoch 0"]}}, 2000)
    assert %{entries: [_, _]} = connect(widget)
  end

  test "every: N, and errors shown, not raised" do
    widget = Samples.new(fn _ -> raise "boom" end, every: 2, id: :samples_test_2)
    connect(widget)

    params = %{"d" => %{"k" => Nx.tensor(1.0)}}
    Tycho.emit(%{}, %{type: :epoch, epoch: 0, params: params})
    Tycho.emit(%{}, %{type: :epoch, epoch: 1, params: params})

    assert_broadcast_event(
      widget,
      "entry",
      %{entry: %{epoch: 1, kind: "error", message: "boom"}},
      2000
    )

    refute_received {:runtime_broadcast, _, _, {:event, "entry", %{entry: %{epoch: 0}}, _}}
  end

  test "an epoch that ends while the function runs waits; the latest replaces it" do
    me = self()

    widget =
      Samples.new(
        fn _, epoch ->
          Process.sleep(150)
          send(me, {:ran, epoch})
          "ok"
        end,
        id: :samples_test_3
      )

    connect(widget)
    params = %{"d" => %{"k" => Nx.tensor(1.0)}}
    for e <- 0..3, do: Tycho.emit(%{}, %{type: :epoch, epoch: e, params: params})

    assert_receive {:ran, 0}, 2000
    assert_receive {:ran, 3}, 2000
    refute_received {:ran, 1}
    refute_received {:ran, 2}
  end

  test "a new run drops what was still being made for the previous one" do
    widget =
      Samples.new(
        fn _, epoch ->
          if epoch == 0, do: Process.sleep(300)
          "made for #{inspect(epoch)}"
        end,
        id: :samples_test_4
      )

    connect(widget)
    params = %{"d" => %{"k" => Nx.tensor(1.0)}}
    Tycho.emit(%{}, %{type: :epoch, epoch: 0, params: params})
    Tycho.emit(%{}, %{type: :start, epoch: 0, params: params})

    assert_broadcast_event(widget, "entry", %{entry: %{epoch: nil}}, 2000)
    ref = widget.ref
    refute_receive {:runtime_broadcast, _, ^ref, {:event, "entry", _, _}}, 500
    assert %{entries: [%{epoch: nil}]} = connect(widget)
  end

  test "rows compare by value: tensors by their numbers, and what looks the same is told apart" do
    t = &Nx.tensor/1

    assert %{right: 2, scored: 2} =
             Samples.show([
               {"x", t.([1, 2]), t.([1.0, 2.0])},
               {"y", Nx.backend_copy(t.([3]), Nx.BinaryBackend), t.([3])}
             ])

    assert %{right: 1, rows: [_, %{ok: false}]} =
             Samples.show([{"x", t.([1, 2]), t.([1, 2])}, {"y", t.([1, 2]), t.([2, 1])}])

    assert %{right: 1, rows: [%{ok: true}, %{ok: false} = r]} =
             Samples.show([{"1+1", 2.0, 2}, {"1+1", 2, "2"}])

    assert {r.output, r.expected} == {"2", ~s("2")}
  end

  test "images keep one scale across epochs when their values allow one" do
    assert %{range: [+0.0, 0.5], fixed: [0, 1], images: %{data: [d]}} =
             Samples.show(Nx.tensor([[[0.0, 0.25], [0.5, 0.5]]]))

    assert Base.decode64!(d) == <<0, 64, 128, 128>>

    assert %{fixed: [-1, 1]} = Samples.show(Nx.tensor([[[-0.5, 0.5]]]))
    assert %{fixed: [0, 255]} = Samples.show(Nx.tensor([[[0, 51]]], type: :u8))
    assert %{fixed: nil, images: %{data: [d]}} = Samples.show(Nx.tensor([[[2.0, 4.0]]]))
    assert Base.decode64!(d) == <<0, 255>>
  end

  test "options that make no sense are refused" do
    fun = fn _ -> "x" end

    for {opts, message} <- [
          {[every: 0], "every: must be a positive integer, got: 0"},
          {[every: 1.5], "every: must be a positive integer, got: 1.5"},
          {[keep: 0], "keep: must be a positive integer, got: 0"},
          {[image: {0, 3}], "image: must be {h, w} or {h, w, c}"},
          {[image: :big], "image: must be {h, w} or {h, w, c}"}
        ] do
      assert_raise ArgumentError, ~r/#{Regex.escape(message)}/, fn -> Samples.new(fun, opts) end
    end
  end

  test "follows one training, and one that goes on keeps the epochs before it" do
    widget = Samples.new(fn _, epoch -> "made for #{inspect(epoch)}" end, id: :samples_test_5)
    connect(widget)
    params = %{"d" => %{"k" => Nx.tensor(1.0)}}

    Tycho.emit(%{}, %{type: :start, run: "a", epoch: 0, params: params})
    assert_broadcast_event(widget, "entry", %{entry: %{epoch: nil}}, 2000)

    Task.async(fn -> Tycho.emit(%{}, %{type: :start, run: "b", epoch: 0, params: params}) end)
    |> Task.await()

    assert_broadcast_event(widget, "notes", %{left: "b trains at the same time as a" <> _}, 2000)
    Tycho.emit(%{}, %{type: :epoch, run: "a", epoch: 0, params: params})
    assert_broadcast_event(widget, "entry", %{entry: %{epoch: 0}}, 2000)
    Tycho.emit(%{}, %{type: :epoch, run: "a", epoch: 1, params: params})
    assert_broadcast_event(widget, "entry", %{entry: %{epoch: 1}}, 2000)
    Tycho.emit(%{}, %{type: :done, run: "a"})

    # The same run, going on from epoch 1: epoch 1 is made again, and what came before stays.
    Tycho.emit(%{}, %{type: :start, run: "a", epoch: 1, params: params})
    Tycho.emit(%{}, %{type: :epoch, run: "a", epoch: 1, params: params})
    assert_broadcast_event(widget, "entry", %{entry: %{epoch: 1}}, 2000)

    assert %{entries: [%{epoch: nil}, %{epoch: 0}, %{epoch: 1, items: ["made for 1"]}]} =
             connect(widget)

    # Into a widget that saw nothing before, its first weights are those of the epoch before.
    fresh = Samples.new(fn _, epoch -> "made for #{inspect(epoch)}" end, id: :samples_test_6)
    connect(fresh)
    Tycho.emit(%{}, %{type: :start, run: "c", epoch: 5, params: params})
    assert_broadcast_event(fresh, "entry", %{entry: %{epoch: 4}}, 2000)
  end

  test "says when the training sends no weights" do
    widget = Samples.new(fn _ -> "x" end, id: :samples_test_7)
    connect(widget)
    Tycho.emit(%{}, %{type: :start, epoch: 0})
    Tycho.emit(%{}, %{type: :epoch, epoch: 0})

    assert_broadcast_event(
      widget,
      "notes",
      %{nothing: "This training sends no weights, so there are no samples to make" <> _},
      2000
    )

    assert %{entries: [], nothing: "This training sends no weights" <> _} = connect(widget)
  end

  test "a function that throws or exits says so, in one line" do
    widget =
      Samples.new(fn _, e -> if e == 0, do: throw(:ball), else: exit(:gone) end,
        id: :samples_test_8
      )

    connect(widget)
    params = %{"d" => %{"k" => Nx.tensor(1.0)}}
    Tycho.emit(%{}, %{type: :epoch, epoch: 0, params: params})

    assert_broadcast_event(
      widget,
      "entry",
      %{entry: %{message: "the function threw :ball"}},
      2000
    )

    Tycho.emit(%{}, %{type: :epoch, epoch: 1, params: params})

    assert_broadcast_event(
      widget,
      "entry",
      %{entry: %{message: "the function exited: :gone"}},
      2000
    )
  end

  test "counts the epochs skipped while the function runs, and how long it takes" do
    widget = Samples.new(fn _ -> Process.sleep(200) end, id: :samples_test_9)
    connect(widget)
    params = %{"d" => %{"k" => Nx.tensor(1.0)}}
    for e <- 0..3, do: Tycho.emit(%{}, %{type: :epoch, epoch: e, params: params})

    # Epochs 1 to 3 end while epoch 0 is made: 3 runs next, 1 and 2 are skipped.
    assert_broadcast_event(widget, "entry", %{entry: %{epoch: 0, ms: ms}, skipped: 2}, 2000)
    assert ms >= 200
    assert_broadcast_event(widget, "entry", %{entry: %{epoch: 3}, skipped: 2}, 2000)
    assert %{skipped: 2, entries: [%{epoch: 0}, %{epoch: 3}]} = connect(widget)
  end

  # 8 pictures of 6 by 6: the first `n` of them different, and the others as the first.
  defp pictures(n) do
    {x, _} = Nx.Random.uniform(Nx.Random.key(1), shape: {8, 6, 6}, type: :f32)
    Nx.take(x, Nx.tensor(for i <- 0..7, do: if(i < n, do: i, else: 0)))
  end

  describe "sent by the training" do
    test "a widget without a function shows them, and says when there are none" do
      widget = Samples.new(id: :samples_sent, run: "sent")
      connect(widget)
      Tycho.emit(%{}, %{type: :start, run: "sent", epoch: 0})
      Tycho.emit(%{"loss" => 1.0}, %{type: :epoch, run: "sent", epoch: 0, language: "python"})
      assert_broadcast_event(widget, "notes", %{nothing: nothing}, 2000)
      assert nothing == "This training has sent no samples yet: run.samples(...) sends them."

      Tycho.Samples.emit([{"2+2", "4", "4"}, {"3+3", "7", "6"}], run: "sent", epoch: 1)
      Tycho.Samples.emit("another", run: "other", epoch: 1)
      Tycho.Samples.emit(pictures(8), run: "sent", epoch: 1, step: 30)
      assert_broadcast_event(widget, "entry", %{entry: %{kind: "images"}}, 2000)

      assert %{nothing: nil, entries: [rows, images]} = connect(widget)
      assert %{epoch: 1, step: nil, kind: "rows", right: 1, scored: 2} = rows
      assert %{step: 30, fixed: [0, 1], images: %{w: 6, h: 6, c: 1, data: data}} = images
      assert length(data) == 8
      Tycho.stop(:samples_sent)
    end

    test "options are checked" do
      assert_raise ArgumentError, ~r/unknown option/, fn -> Samples.new(every: 2) end
      assert_raise ArgumentError, ~r/unknown option/, fn -> Tycho.Samples.emit("a", at: 2) end
    end

    @tag :tmp_dir
    test "a recording and its report keep them, and the training made again replaces them",
         %{tmp_dir: dir} do
      path = Path.join(dir, "gan.tycho")
      recorder = Tycho.record(path)

      for from <- [0, 1] do
        Tycho.emit(%{}, %{type: :start, run: "gan", epoch: from, epochs: 2})
        if from == 0, do: Tycho.Samples.emit(pictures(1), run: "gan")

        for e <- from..1 do
          Tycho.Samples.emit(pictures(8 - from), run: "gan", epoch: e)
          Tycho.emit(%{"d_loss" => 1.0}, %{type: :epoch, run: "gan", epoch: e})
        end
      end

      Tycho.emit(%{}, %{type: :done, run: "gan", status: :completed})
      Tycho.Recorder.stop(recorder)

      assert [%{epoch: nil}, %{epoch: 0}, %{epoch: 1, outputs: last, range: {lo, hi}}] =
               Tycho.Samples.read(path, run: "gan")

      assert Nx.shape(last) == {8, 6, 6, 1} and lo >= 0 and hi <= 1
      assert Nx.to_binary(last[0]) == Nx.to_binary(last[7])

      [run | _] = Tycho.Runs.list(path)
      assert :samples in Tycho.Run.analyses(run)
      assert length(Tycho.Samples.read(run)) == 3
      assert Tycho.Report.html(run, analyses: [:samples]) =~ "What it produces"
    end

    test "all alike is an alert, once it lasts, and goes when they are not" do
      :telemetry_test.attach_event_handlers(self(), [[:tycho, :event]])

      alerts = fn kinds ->
        kinds
        |> Enum.with_index()
        |> Enum.reduce(Tycho.Health.new(), fn {samples, e}, state ->
          Tycho.Samples.emit(samples, run: "g", epoch: e)
          assert_receive {[:tycho, :event], _, m, %{type: :samples} = meta}, 1000
          Tycho.Health.observe(state, m, meta)
        end)
        |> Tycho.Health.alerts()
        |> Enum.filter(&(&1.id == "alike"))
      end

      one = pictures(1)
      assert [%{active: true, level: "warning", detail: detail}] = alerts.([one, one, one])
      assert detail =~ "all are nearly the same" and detail =~ "3 times in a row"
      assert alerts.([one, one]) == []
      assert [%{active: true}] = alerts.([pictures(8), pictures(2), pictures(2)])
      assert [%{active: false}] = alerts.([one, one, one, pictures(8)])
      assert alerts.(List.duplicate(pictures(4), 5)) == []

      # Texts, and too few of them to say anything.
      assert [%{hint: hint}] = alerts.(List.duplicate(["the", "the ", "the", "the"], 3))
      assert hint =~ "prompt"
      assert alerts.(List.duplicate(["the", "the", "the"], 5)) == []
      assert alerts.(List.duplicate(["a", "b", "a", "a"], 5)) == []
    end
  end
end
