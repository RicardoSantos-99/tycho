defmodule Tycho.ReportTest do
  use ExUnit.Case, async: false

  alias Tycho.{Report, Runs}

  @moduletag :tmp_dir

  # A run with weights, gradients, timing and validation, by hand.
  def record_run(dir, name \\ "adam") do
    path = Path.join(dir, "#{name}.tycho")
    topology = Tycho.Topology.new(3, [{2, :tanh}])
    Tycho.record(path, run: name, model: topology, hyperparams: [lr: 0.1], note: "a <note>")

    params = %{
      "dense_0" => %{"kernel" => Nx.iota({3, 2}, type: :f32), "bias" => Nx.tensor([0.0, 0.1])}
    }

    timing = %{steps: 2, compute: 0.08, data: 0.01, overhead: 0.01, seconds: 0.1}
    base = %{run: name}
    Tycho.emit(%{}, Map.merge(base, %{type: :start, epochs: 3, params: params}))

    for e <- 0..2 do
      loss = 1.0 / (e + 1)

      Tycho.emit(
        %{"loss" => loss},
        Map.merge(base, %{type: :step, step: e * 2 + 1, epoch: e, timing: timing})
      )

      Tycho.emit(
        %{"loss" => loss, "validation_loss" => loss + 0.1, "accuracy" => 1 - loss / 2},
        Map.merge(base, %{
          type: :epoch,
          epoch: e,
          step: e * 2 + 2,
          params: params,
          gradients: params,
          timing: timing
        })
      )
    end

    Tycho.emit(%{}, Map.merge(base, %{type: :done, status: :completed, epoch: 2}))
    Process.sleep(50)
    path
  end

  defp script(html, id) do
    [_, json] = Regex.run(~r{<script type="application/json" id="#{id}">(.*?)</script>}s, html)
    json |> :json.decode(:ok, %{null: nil}) |> elem(0)
  end

  test "a self-contained page: the run, its curves and its widgets", %{tmp_dir: dir} do
    path = record_run(dir)
    [run] = Runs.list(dir)

    # Nothing else sees the report's replay of the run.
    me = self()
    Tycho.listen(:report_spy, fn _, meta -> send(me, {:spied, meta[:run]}) end)
    out = Report.write(run, Path.join(dir, "out/report.html"))
    Tycho.stop(:report_spy)
    refute_received {:spied, _}

    html = File.read!(out)
    assert html =~ "<!DOCTYPE html>" and html =~ "<title>adam · Tycho report</title>"
    # No network: every script is inline.
    refute html =~ ~r/<script[^>]+src=/
    # (the SVG namespace is a name, not a request)
    refute html |> String.replace("http://www.w3.org/2000/svg", "") |> String.contains?("http")

    header = script(html, "tv-report")
    assert header["title"] == "adam"
    assert header["run"]["note"] == "a <note>"
    assert header["run"]["hyperparams"] == %{"lr" => "0.1"}
    assert header["steps"]["loss"] == [[1, 1.0], [3, 0.5], [5, 1 / 3]]

    assert Enum.map(header["sections"], & &1["id"]) ==
             ~w(diagnosis health performance histograms gradient_flow graph)

    # The note's "<" cannot close the script it is in.
    refute html =~ "a <note>"

    modules = script(html, "tv-modules")

    assert Map.keys(modules["mains"]) |> Enum.sort() ==
             Enum.sort([
               "report",
               "Tycho.Kino.Diagnosis",
               "Tycho.Kino.Health",
               "Tycho.Kino.Performance",
               "Tycho.Kino.Histograms",
               "Tycho.Kino.GradientFlow",
               "Tycho.Kino.Graph"
             ])

    assert Map.has_key?(modules["files"], "ui.js") and Map.has_key?(modules["files"], "chart.js")

    # The widgets' state at the end of the run.
    assert script(html, "tv-p-health")["checks"] > 0
    # Under the run's name, not the one the report replays it with.
    assert script(html, "tv-p-health")["run"] == "adam"
    refute html =~ "tycho report "
    assert [_, _, _] = script(html, "tv-p-performance")["epochs"]

    # The widgets are gone afterwards.
    refute Enum.any?(:telemetry.list_handlers([]), &match?({{Tycho.Report, _}, _}, &1.id))
    assert File.exists?(path)
  end

  # A report has them all in one page, where the style of one would reach the others.
  test "its widgets share no CSS class of their own" do
    {:ok, source} = File.read("lib/tycho/report.ex")
    kinds = Regex.scan(~r/^    (\w+): \{Tycho\.Kino\./m, source, capture: :all_but_first)
    assert length(kinds) >= 13

    classes =
      for [kind] <- kinds,
          js = File.read!("lib/tycho/kino/#{kind}.js"),
          [class] <- Regex.scan(~r/\.(t[a-z]-[\w-]+)/, js, capture: :all_but_first),
          not String.starts_with?(class, "tv-"),
          uniq: true,
          do: {class, kind}

    shared =
      classes
      |> Enum.group_by(&elem(&1, 0), &elem(&1, 1))
      |> Enum.filter(&match?({_, [_, _ | _]}, &1))

    assert length(classes) > 50 and shared == []
  end

  test "the layers from the input side to the output, as the recorded model has them", %{
    tmp_dir: dir
  } do
    # By name, the last layer would come first.
    model =
      Axon.input("x", shape: {nil, 2})
      |> Axon.dense(3, name: "stem")
      |> then(&Axon.add(&1, Axon.dense(&1, 3, name: "middle")))
      |> Axon.dense(1, name: "answer")

    path = Path.join(dir, "named.tycho")
    Tycho.record(path, run: "named", model: model)
    params = Map.new(~w(stem middle answer), &{&1, %{"kernel" => Nx.iota({2, 2}, type: :f32)}})
    Tycho.emit(%{}, %{run: "named", type: :start, epochs: 2})

    for e <- 0..1 do
      meta = %{run: "named", type: :epoch, epoch: e, step: e + 1, params: params}
      Tycho.emit(%{"loss" => 1 / (e + 1)}, Map.put(meta, :gradients, params))
    end

    Tycho.emit(%{}, %{run: "named", type: :done, status: :completed, epoch: 1})
    html = Report.html(path)
    names = &Enum.map(&1, fn layer -> layer["name"] end)

    assert names.(script(html, "tv-p-gradient_flow")["rows"]) == ~w(stem middle answer)
    [first | _] = script(html, "tv-p-histograms")["history"]
    assert names.(first["layers"]) == ~w(stem middle answer)
  end

  test "the weights of a long run: the same epochs every time, spread, first and last in",
       %{tmp_dir: dir} do
    path = Path.join(dir, "long.tycho")
    Tycho.record(path, run: "long")
    base = %{run: "long"}
    Tycho.emit(%{}, Map.merge(base, %{type: :start, epochs: 100}))

    for e <- 0..99 do
      params = %{"dense_0" => %{"kernel" => Nx.multiply(Nx.iota({3, 2}, type: :f32), e)}}
      meta = %{type: :epoch, epoch: e, step: e + 1, params: params, gradients: params}
      Tycho.emit(%{"loss" => 1 / (e + 1)}, Map.merge(base, meta))
    end

    Tycho.emit(%{}, Map.merge(base, %{type: :done, status: :completed, epoch: 99}))
    Process.sleep(50)

    shown = fn ->
      html = Report.html(path)

      {Enum.map(script(html, "tv-p-histograms")["history"], & &1["epoch"]),
       Enum.map(script(html, "tv-p-gradient_flow")["columns"], & &1["epoch"])}
    end

    # The widgets used to be asked before their relay had passed them every epoch: a report
    # showed some, not the same from one writing to the next.
    {weights, gradients} = first = shown.()
    assert shown.() == first and shown.() == first
    assert length(weights) == 60 and hd(weights) == 0 and List.last(weights) == 99
    assert weights == Enum.sort(weights) and weights == Enum.uniq(weights)
    gaps = weights |> Enum.chunk_every(2, 1, :discard) |> Enum.map(fn [a, b] -> b - a end)
    assert Enum.max(gaps) <= 2
    assert gradients == weights
  end

  test "from a file, by run name; options", %{tmp_dir: dir} do
    record_run(dir, "a")
    path = record_run(dir, "b")

    File.write!(
      Path.join(dir, "both.tycho"),
      File.read!(Path.join(dir, "a.tycho")) <> File.read!(path)
    )

    both = Path.join(dir, "both.tycho")

    assert script(Report.html(both), "tv-report")["title"] == "b"
    html = Report.html(both, run: "a", title: "Run A", analyses: [:health])
    assert script(html, "tv-report")["title"] == "Run A"
    assert script(html, "tv-report")["run"]["name"] == "a"
    assert [%{"id" => "health"}] = script(html, "tv-report")["sections"]

    assert_raise ArgumentError, ~r/no run named "c"/, fn -> Report.html(both, run: "c") end

    assert_raise ArgumentError, ~r/unknown analysis :loss/, fn ->
      Report.html(path, analyses: [:loss])
    end

    assert_raise ArgumentError, ~r/unknown option/, fn -> Report.html(path, colour: :red) end

    # A run without recorded weights has no weights to show.
    [run] = Runs.list(path)
    no_weights = %{run | has: run.has -- [:params, :gradients]}
    sections = script(Report.html(no_weights), "tv-report")["sections"]
    assert Enum.map(sections, & &1["id"]) == ~w(diagnosis health performance)
  end

  test "what was changed while it trained is marked", %{tmp_dir: dir} do
    path = Path.join(dir, "changed.tycho")
    recorder = Tycho.record(path, run: "changed")
    Tycho.emit(%{}, %{type: :start, run: "changed", epochs: 2, learning_rate: 0.01})

    change = fn change -> Tycho.emit(%{}, Map.merge(%{type: :change, run: "changed"}, change)) end

    for e <- 0..1 do
      for s <- 1..4 do
        Tycho.emit(%{"loss" => 1 / (e * 4 + s)}, %{
          type: :step,
          run: "changed",
          epoch: e,
          step: e * 4 + s
        })

        if e == 1 and s == 1 do
          rate = %{change: :learning_rate, epoch: 1, step: 5}
          change.(Map.merge(rate, %{value: 0.005, previous: 0.01}))
          change.(Map.put(rate, :error, "it cannot"))
          change.(%{change: :checkpoint, epoch: 1, step: 5, reason: "asked"})
        end
      end

      Tycho.emit(%{"loss" => 0.5}, %{type: :epoch, run: "changed", epoch: e, step: e * 4 + 4})
    end

    Tycho.Recorder.stop(recorder)

    assert [%{"at" => 1.25, "step" => 5, "text" => "learning rate 0.01 → 0.005"}] =
             path |> Report.html(analyses: []) |> script("tv-report") |> Map.fetch!("changes")
  end

  test "odd inputs raise with what to give", %{tmp_dir: dir} do
    path = record_run(dir)
    [run] = Runs.list(dir)

    for {opts, message} <- [
          {[smoothing: "abc"], ~r/smoothing: is a number from 0/},
          {[smoothing: 1], ~r/smoothing: is a number from 0/},
          {[smoothing: -0.1], ~r/smoothing: is a number from 0/},
          {[max_points: 0], ~r/max_points: is a positive integer, got: 0/},
          {[max_points: "10"], ~r/max_points: is a positive integer/},
          {[max_points: 2.5], ~r/max_points: is a positive integer/},
          {[title: %{}], ~r/title: is a string/},
          {[analyses: %{}], ~r/unknown analysis %\{\}/}
        ] do
      assert_raise ArgumentError, message, fn -> Report.html(run, opts) end
    end

    # nil is the default.
    page = Report.html(run, smoothing: nil, max_points: nil, title: 42)
    assert script(page, "tv-report")["smoothing"] == 0.6
    assert script(page, "tv-report")["title"] == "42"

    for other <- [nil, 42, %{name: "adam"}, String.to_charlist(path)] do
      assert_raise ArgumentError, ~r/a run \(of Tycho.Runs.list\/1\) or a recording's path/, fn ->
        Report.html(other)
      end
    end

    assert_raise ArgumentError, ~r/is a folder: give one of its recordings/, fn ->
      Report.html(dir)
    end

    assert_raise ArgumentError, ~r/is a folder: give the file to write/, fn ->
      Report.write(run, dir)
    end

    assert_raise ArgumentError, ~r/the path of the file to write, got: 42/, fn ->
      Report.write(run, 42)
    end

    # A run without a file has no events for the widgets.
    page = Report.html(%{run | path: nil})
    assert script(page, "tv-report")["sections"] == []
  end

  test "the network with every weight, at as many epochs as fit", %{tmp_dir: dir} do
    epochs = fn name, units ->
      topology = Tycho.Topology.new(8, [{units, :relu}, {units, :relu}, {1, :linear}])
      path = Path.join(dir, "#{name}.tycho")
      Tycho.record(path, run: name, model: topology)

      params =
        for {{i, o}, l} <- Enum.with_index([{8, units}, {units, units}, {units, 1}]), into: %{} do
          {"dense_#{l}",
           %{"kernel" => Nx.broadcast(0.5, {i, o}), "bias" => Nx.broadcast(0.0, {o})}}
        end

      Tycho.emit(%{}, %{run: name, type: :start, epochs: 4})

      for e <- 0..3,
          do: Tycho.emit(%{"loss" => 1.0}, %{run: name, type: :epoch, epoch: e, params: params})

      Tycho.emit(%{}, %{run: name, type: :done, status: :completed, epoch: 3})
      Process.sleep(100)

      page = Report.html(path, analyses: [:graph])
      graph = script(page, "tv-p-graph")
      # The map of the layers keeps every epoch; the weights, those that fit.
      assert length(graph["stats"]) == 4
      Enum.map(graph["history"], & &1["epoch"])
    end

    # 8 x 40 x 40 x 1: 2,081 weights, every epoch. 8 x 440 x 440 x 1: 198,441, two of them,
    # the first and the last. 8 x 800 x 800 x 1: 648,801, the last only.
    assert epochs.("small", 40) == [0, 1, 2, 3]
    assert epochs.("wide", 440) == [0, 3]
    assert epochs.("wider", 800) == [3]
  end

  test "JSON for the page" do
    json = fn term -> term |> Tycho.JSON.encode() |> IO.iodata_to_binary() end

    assert json.(%{a: [1, 2.5, nil, true], b: {:x, "y"}}) in [
             ~s({"a":[1,2.5,null,true],"b":["x","y"]}),
             ~s({"b":["x","y"],"a":[1,2.5,null,true]})
           ]

    assert json.("</script> & \"q\" \\ \n é \u2028") ==
             ~s("\\u003c/script\\u003e \\u0026 \\"q\\" \\\\ \\n é \\u2028")

    assert json.(~U[2026-01-02 03:04:05Z]) == ~s("2026-01-02T03:04:05Z")
    assert json.(MapSet.new([1])) == "[1]"

    for term <- [%{"k" => [1.0e-12, -3, "ü<"]}, [%{}, []]] do
      assert term |> json.() |> :json.decode() == term
    end
  end
end
