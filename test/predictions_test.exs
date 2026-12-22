defmodule Tycho.PredictionsTest do
  use ExUnit.Case, async: false

  import Kino.Test

  alias Tycho.Kino.{Calibration, Confusion, Regression, Slices, Threshold}
  alias Tycho.Predictions

  setup :configure_livebook_bridge

  @names ["age", "income", "height"]

  defp x(n \\ 120), do: Nx.Random.key(3) |> Nx.Random.normal(shape: {n, 3}) |> elem(0)
  defp y(x), do: Nx.greater(x[[.., 0]], 0) |> Nx.as_type(:s64)

  # What a model of two classes says, better at each epoch, and wrong where the income is high.
  defp probs(x, epoch) do
    z = Nx.multiply(x[[.., 0]], epoch + 1)
    z = Nx.select(Nx.greater(x[[.., 1]], 1), Nx.negate(z), z)
    p = Nx.sigmoid(z)
    Nx.stack([Nx.subtract(1, p), p], axis: 1)
  end

  defp train(run, x, y, send, epochs \\ 0..2) do
    Tycho.emit(%{}, %{type: :start, run: run, epochs: 3, epoch: Enum.at(epochs, 0)})

    for e <- epochs do
      send.(x, y, e)

      Tycho.emit(%{"loss" => 1.0}, %{type: :epoch, run: run, epoch: e, params: %{e: Nx.tensor(e)}})
    end

    Tycho.emit(%{}, %{type: :done, run: run, status: :completed})
  end

  defp classes(run, opts \\ []) do
    fn x, y, e ->
      opts = if e == 0, do: opts, else: Keyword.drop(opts, [:inputs])
      Predictions.emit(probs(x, e), y, [run: run, epoch: e] ++ opts)
    end
  end

  defp numbers(run, opts \\ []) do
    fn x, y, e ->
      opts = if e == 0, do: opts, else: Keyword.drop(opts, [:inputs])
      told = Nx.multiply(x[[.., 0]], e)
      Predictions.emit(told, y, [run: run, epoch: e, task: :regression] ++ opts)
    end
  end

  defp shows(widget, id) do
    :sys.get_state(widget.pid)
    Process.sleep(300)
    Tycho.stop(id)
    connect(widget, nil, 10_000)
  end

  describe "the widgets without the model show what they do with it" do
    test "of classes" do
      x = x()
      y = y(x)
      model = fn %{e: e}, x -> probs(x, Nx.to_number(e)) end
      named = [classes: ["no", "yes"], run: "sent"]
      table = [features: @names]

      for {module, opts} <- [
            {Confusion, named ++ table},
            {Calibration, named},
            {Threshold, named ++ [cost: {5, 1}]},
            {Slices, named ++ table ++ [by: [:class, {:feature, "age"}]]}
          ] do
        with_it = module.new(model, x, y, [id: :with_it] ++ opts)
        sent = module.new([id: :sent] ++ opts)
        assert %{waiting: "Waiting for the predictions" <> _, sent: 0} = connect(sent)
        train("sent", x, y, classes("sent", inputs: x))
        expected = shows(with_it, :with_it)
        {times, got} = Map.pop(shows(sent, :sent), :sent)
        assert times == 1
        assert got == expected, inspect(module)
      end
    end

    test "of numbers" do
      x = x()
      y = x[[.., 0]]
      model = fn %{e: e}, x -> Nx.multiply(x[[.., 0..0]], e) end

      for {module, opts} <- [{Regression, target: "price"}, {Slices, []}] do
        opts = [features: @names, run: "sent"] ++ opts
        with_it = module.new(model, x, y, [id: :with_it] ++ opts)
        sent = module.new([id: :sent] ++ opts)
        train("sent", x, y, numbers("sent", inputs: x))
        assert Map.delete(shows(sent, :sent), :sent) == shows(with_it, :with_it), inspect(module)
      end
    end
  end

  test "without the rows, each is told by its place in the data" do
    x = x()
    widget = Confusion.new(id: :no_inputs, run: "sent")
    send = classes("sent", index: Enum.map(0..119, &(&1 * 10)), rows: 1200)
    train("sent", x, y(x), send)
    %{opts: client, history: history} = shows(widget, :no_inputs)
    assert client.rows == 1200 and Enum.at(client.indices, 2) == 20
    assert client.inputs == ["row"] and Enum.at(client.samples, 2) == [20.0]
    assert length(history) == 3

    # And there is nothing to search in that.
    slices = Slices.new(id: :no_inputs, run: "sent")
    train("sent", x, y(x), send)

    assert %{searched: false, why_not: "asked", groupings: [%{name: "class"}]} =
             shows(slices, :no_inputs)
  end

  test "the rows may come at a later epoch than the names of the classes" do
    x = x()
    bytes = &(&1 |> Nx.as_type(:f32) |> Nx.to_binary())

    # The names with the first epoch only, and the rows with the one of `at`.
    send = fn at ->
      fn x, y, e ->
        sent = %{
          task: "classification",
          shape: [120, 2],
          outputs: bytes.(probs(x, e)),
          y: bytes.(y),
          index: for(i <- 0..119, into: <<>>, do: <<i::32-little>>),
          rows: 120
        }

        sent = if e == 0, do: Map.put(sent, :classes, ["no", "yes"]), else: sent
        rows = %{inputs: %{shape: [120, 3], type: "f32", data: bytes.(x)}, features: @names}
        sent = if e == at, do: Map.merge(sent, rows), else: sent
        Tycho.emit(%{}, %{type: :predictions, run: "sent", epoch: e, predictions: sent})
      end
    end

    for at <- [1, 2] do
      confusion = Confusion.new(id: :later, run: "sent")
      examples = Tycho.Kino.Examples.new(id: :later_examples, run: "sent")
      train("sent", x, y(x), send.(at))

      shown = shows(confusion, :later)
      assert shown.opts.classes == ["no", "yes"]
      assert shown.opts.inputs == @names

      for {a, b} <- Enum.zip(hd(shown.opts.samples), Nx.to_list(x[0])),
          do: assert_in_delta(a, b, 0.001)

      assert Enum.map(shown.history, & &1.epoch) == [0, 1, 2]

      shown = shows(examples, :later_examples)
      assert Enum.map(shown.classes, & &1.name) == ["no", "yes"]
      assert length(shown.inputs) == 120
      assert Enum.map(shown.columns, & &1.epoch) == [0, 1, 2]
    end

    # Too late to go back to the first ones: those since, and never a part as if it were all.
    confusion = Confusion.new(id: :later, run: "sent")
    train("sent", x, y(x), send.(5), 0..6)
    shown = shows(confusion, :later)
    assert Enum.map(shown.history, & &1.epoch) == [5, 6]
    assert shown.opts.inputs == @names
  end

  @tag :tmp_dir
  test "the diagnosis of a recording says what the widgets find in them", %{tmp_dir: dir} do
    x = x(400)

    for {name, y, send, sources} <- [
          {"classes", y(x), &classes(&1, inputs: x), ["calibration", "slices"]},
          {"numbers", x[[.., 0]], &numbers(&1, inputs: x), ["regression"]}
        ] do
      path = Path.join(dir, name <> ".tycho")
      rec = Tycho.record(path, until: :stop, git: false)
      train(name, x, y, send.(name))
      :sys.get_state(rec)
      Tycho.Recorder.stop(rec)

      found = Tycho.diagnose(path).findings
      assert sources -- Enum.map(found, & &1.source) == []
      assert Enum.all?(found, &(&1.source not in sources or &1.epoch == 2))

      # As the report, whose widgets found them.
      page = Tycho.Report.html(path)
      for f <- found, f.source in sources, do: assert(page =~ f.title)

      # What was said while it trained is not said again.
      rec = Tycho.record(path, until: :stop, git: false)
      said = [%{id: "x", level: "good", title: "Said then"}]

      train(name, x, y, fn x, y, e ->
        send.(name).(x, y, e)
        for s <- sources, e == 2, do: Tycho.Diagnosis.report(s, said, run: name, epoch: e)
      end)

      :sys.get_state(rec)
      Tycho.Recorder.stop(rec)
      again = for f <- Tycho.diagnose(path).findings, f.source in sources, do: f.title
      assert Enum.uniq(again) == ["Said then"]
    end
  end

  test "texts, and the names of the classes, from the training" do
    x = x(4)

    meta = %{
      type: :predictions,
      run: "sent",
      epoch: 0,
      predictions: %{
        task: "classification",
        shape: [4, 1],
        outputs: <<0.9::float-32-little, 0.2::float-32-little, 0.8::float-32-little, 0::32>>,
        y: <<1.0::float-32-little, 0::32, 0::32, 0::32>>,
        index: <<0::32-little, 1::32-little, 2::32-little, 3::32-little>>,
        rows: 4,
        texts: ["good film", "bad film", "not good", "awful"],
        classes: ["bad", "good"]
      }
    }

    widget = Confusion.new(id: :texts, run: "sent")
    Tycho.emit(%{}, meta)
    %{opts: client} = shows(widget, :texts)
    assert client.classes == ["bad", "good"] and client.texts |> hd() == "good film"
    assert Nx.shape(x) == {4, 3}
  end

  test "the columns that hold categories show their names", %{} do
    x = x(200)
    color = Nx.tensor(for i <- 0..199, do: [rem(i, 3)])
    inputs = Nx.concatenate([x[[.., 0..0]], color], axis: 1)

    about = [
      inputs: inputs,
      features: ["size", "color"],
      categories: %{"color" => ["red", "green", "nan"]},
      classes: ["no", "yes"]
    ]

    alias Tycho.Kino.Examples

    widgets = [confusion: Confusion, slices: Slices, examples: Examples]
    widgets = for {id, module} <- widgets, do: {id, module.new(id: id, run: "sent")}

    train("sent", x, y(x), fn x, y, e ->
      opts = if e == 0, do: about, else: []
      z = Nx.select(Nx.equal(color[[.., 0]], 1), Nx.negate(x[[.., 0]]), x[[.., 0]])
      p = Nx.sigmoid(Nx.multiply(z, e + 1))
      Predictions.emit(Nx.new_axis(p, 1), y, [run: "sent", epoch: e] ++ opts)
    end)

    [confusion, slices, examples] = for {id, widget} <- widgets, do: shows(widget, id)
    assert %{inputs: ["size", "color"], classes: ["no", "yes"]} = confusion.opts
    assert for([_, c] <- Enum.take(confusion.opts.samples, 4), do: c) == ~w(red green nan red)
    assert [_, "green"] = Enum.at(examples.inputs, 1)
    assert examples.features == ["size", "color"]
    assert inspect(slices, limit: :infinity) =~ "color = green"

    # Of a model of numbers.
    widget = Regression.new(id: :regression, run: "sent")
    about = Keyword.delete(about, :classes)
    train("sent", x, x[[.., 0]], numbers("sent", about))
    client = shows(widget, :regression)
    assert Enum.take(List.last(client.inputs), 3) == ["red", "green", "nan"]
  end

  test "other rows start the widget again, the same ones do not" do
    widget = Confusion.new(id: :rows, run: "sent")
    a = x(50)
    b = x(60)
    train("sent", a, y(a), classes("sent"))
    train("sent", a, y(a), classes("sent"), 0..1)
    Process.sleep(300)
    assert %{sent: 1, history: [_, _]} = connect(widget)
    train("sent", b, y(b), classes("sent"), 0..0)
    assert %{sent: 2, opts: %{rows: 60}, history: [_]} = shows(widget, :rows)
  end

  test "another training at the same time is left out, and its rows with it" do
    widget = Confusion.new(id: :two)
    {a, b} = {x(50), x(60)}

    me = self()

    other =
      spawn_link(fn ->
        receive do: (:go -> :ok)
        Tycho.emit(%{}, %{type: :start, run: "two"})
        classes("two").(b, y(b), 0)
        Tycho.emit(%{}, %{type: :epoch, run: "two", epoch: 0})
        send(me, :gone)
        receive do: (:end -> :ok)
      end)

    Tycho.emit(%{}, %{type: :start, run: "one"})
    classes("one").(a, y(a), 0)
    send(other, :go)
    assert_receive :gone, 5000
    classes("one").(a, y(a), 1)
    assert %{opts: %{rows: 50}, sent: 1, history: [_, _], left: left} = shows(widget, :two)
    assert left =~ "two"
    send(other, :end)
  end

  test "it says why there is nothing to see" do
    x = x()
    regression = Regression.new(id: :why, run: "sent")
    train("sent", x, y(x), classes("sent"))
    assert %{waiting: "Epoch 3: these are probabilities" <> _} = shows(regression, :why)

    confusion = Confusion.new(id: :why, run: "sent")
    train("sent", x, y(x), numbers("sent"))
    assert %{waiting: "Epoch 3: these are numbers" <> _} = shows(confusion, :why)

    confusion = Confusion.new(id: :why, run: "sent")
    train("sent", x, y(x), fn _, _, _ -> :ok end)
    assert %{waiting: "sent ended, and sent no predictions" <> _} = shows(confusion, :why)

    names = Confusion.new(id: :why, run: "sent", classes: ~w(a b c))
    train("sent", x, y(x), classes("sent"), 0..0)
    assert %{waiting: "Epoch 1: classes: has 3 names, the model 2 classes"} = shows(names, :why)
  end

  describe "the examples of a classifier's predictions" do
    alias Tycho.Kino.Examples

    test "are followed with their inputs and names" do
      x = x(1500)
      widget = Examples.new(id: :examples, run: "sent")
      tracker = Tycho.Examples.track(run: "sent")
      train("sent", x, y(x), classes("sent", inputs: x))
      client = connect(widget, nil, 10_000)
      Tycho.stop(:examples)
      result = Tycho.Examples.result(tracker)
      Tycho.Examples.stop(tracker)

      # Evenly spaced, the last row among them, and what is worked out is of every epoch.
      assert client.n == 1000 and List.last(client.indices) == 1499
      assert length(client.columns) == 3 and client.stats.epochs == 3
      assert length(client.inputs) == 1000 and client.features == ["x1", "x2", "x3"]
      at = Enum.at(client.indices, 700)
      assert_in_delta hd(Enum.at(client.inputs, 700)), Nx.to_number(x[at][0]), 0.001
      assert client.labels == x |> y() |> Nx.take(Nx.tensor(client.indices)) |> Nx.to_flat_list()

      # The same as those a model here would have, by category.
      expected =
        for(e <- 0..2, do: x |> probs(e) |> Tycho.Examples.observe(y(x)) |> Map.put(:epoch, e))
        |> Enum.map(fn obs ->
          Map.new(obs, fn
            {:epoch, e} -> {:epoch, e}
            {k, list} -> {k, Enum.map(client.indices, &Enum.at(list, &1))}
          end)
        end)
        |> Tycho.Examples.analyze(client.labels, client.indices)

      assert result.counts == expected.counts
      assert client.stats.counts == Map.new(expected.counts, fn {k, v} -> {to_string(k), v} end)
    end

    test "are left for those of Examples.emit/3, when a training sends both" do
      {x, few} = {x(200), x(50)}
      widget = Examples.new(id: :examples, run: "sent")
      tracker = Tycho.Examples.track(run: "sent")

      both = fn x, y, e ->
        if e != 1, do: classes("sent", inputs: x).(x, y, e)
        Tycho.Examples.emit(probs(few, e), y(few), run: "sent", epoch: e)
        if e == 1, do: classes("sent").(x, y, e)
      end

      train("sent", x, y(x), both)
      client = connect(widget, nil, 10_000)
      assert client.n == 50 and length(client.columns) == 3
      assert length(Tycho.Examples.result(tracker).examples) == 50

      # And taken again of the next training, which sends no others.
      train("sent", x, y(x), classes("sent"))
      client = connect(widget, nil, 10_000)
      assert client.n == 200 and length(client.columns) == 3
      assert length(Tycho.Examples.result(tracker).examples) == 200
      Tycho.stop(:examples)
      Tycho.Examples.stop(tracker)
    end

    test "are none of a model of numbers" do
      x = x()
      widget = Examples.new(id: :examples, run: "sent")
      train("sent", x, y(x), numbers("sent"))
      client = connect(widget, nil, 10_000)
      Tycho.stop(:examples)
      assert client.n == 0 and client.ended =~ "sent"
    end
  end

  test "the options that need the data are refused" do
    assert_raise ArgumentError, ~r/samples/, fn -> Confusion.new(samples: 10) end
    assert_raise ArgumentError, ~r/cost/, fn -> Threshold.new(cost: 3) end
  end

  @tag :tmp_dir
  test "a recording gives them back, and its report shows them", %{tmp_dir: dir} do
    path = Path.join(dir, "sent.tycho")
    recorder = Tycho.Recorder.start(path, id: :sent_rec, run: "sent")
    x = x(400)
    named = [index: Enum.to_list(0..399), inputs: x]
    train("sent", x, y(x), classes("sent", named))
    Tycho.Recorder.stop(recorder)

    assert [%{epoch: 0}, %{epoch: 1}, %{epoch: 2} = last] = Predictions.read(path)
    assert last.task == :classification and last.run == "sent" and last.rows == 400
    assert Nx.to_binary(last.inputs) == Nx.to_binary(x)
    assert Nx.to_flat_list(last.y) == Nx.to_flat_list(y(x))

    assert Tycho.Calibration.measure(last.outputs, last.y).accuracy > 0.5

    assert last.outputs
           |> Nx.subtract(probs(x, 2))
           |> Nx.abs()
           |> Nx.reduce_max()
           |> Nx.to_number() < 1.0e-6

    assert Predictions.read(path, run: "other") == []

    [run] = Tycho.Runs.list(path)

    assert Enum.filter(
             Tycho.Run.analyses(run),
             &(&1 in ~w(confusion calibration threshold regression slices examples)a)
           ) ==
             ~w(confusion calibration threshold slices examples)a

    # What the widgets find is for the report, and nobody else.
    me = self()
    :telemetry.attach(:sent_report, Tycho.event(), fn _, _, meta, _ -> send(me, meta) end, nil)
    {took, _} = :timer.tc(fn -> Tycho.Report.write(run, Path.join(dir, "r.html")) end)
    :telemetry.detach(:sent_report)
    refute_received %{type: _}
    assert took < 8_000_000
    html = File.read!(Path.join(dir, "r.html"))
    assert html =~ "The errors concentrate where feature 1"
  end

  describe "several labels a row" do
    alias Tycho.Kino.Labels

    @genres ["drama", "comedy", "war"]

    defp several(x), do: Nx.greater(x, Nx.tensor([0.0, 0.5, 1.5]))

    # Better at each epoch, and never sure of the last one.
    defp scores(x, e) do
      z = Nx.multiply(Nx.subtract(x, Nx.tensor([0.0, 0.5, 1.5])), e)
      Nx.multiply(Nx.sigmoid(z), Nx.tensor([1.0, 1.0, 0.45]))
    end

    defp labels(run, opts \\ []) do
      fn x, _, e ->
        opts = if e == 0, do: opts, else: []
        Predictions.emit(scores(x, e), several(x), [run: run, epoch: e] ++ opts)
      end
    end

    test "the panel shows without the model what it does with it" do
      x = x(400)
      model = fn %{e: e}, x -> scores(x, Nx.to_number(e)) end
      titles = for i <- 0..399, do: "film #{i}"
      opts = [run: "sent", threshold: 0.4, text: titles]

      with_it =
        Labels.new(model, x, several(x), opts ++ [id: :with_it, labels: @genres])

      sent = Labels.new([id: :sent] ++ opts)
      assert %{waiting: "Waiting for the labels" <> _} = connect(sent)
      train("sent", x, nil, labels("sent", classes: @genres))
      expected = shows(with_it, :with_it)
      {times, got} = Map.pop(shows(sent, :sent), :sent)
      assert times == 1 and length(got.epochs) == 3
      assert Enum.any?(got.last.wrong, &match?(%{missed: [%{text: "film " <> _} | _]}, &1))
      assert Map.delete(got, :linked) == Map.delete(expected, :linked)
    end

    test "the panels of one answer a row say what these are, and the other way around" do
      x = x()

      for {module, id} <- [{Confusion, :c}, {Slices, :s}, {Regression, :r}, {Threshold, :t}] do
        widget = module.new(id: id, run: "sent")
        train("sent", x, nil, labels("sent"))
        assert %{waiting: text} = shows(widget, id)
        assert text =~ ~r/these are several labels a row.*Tycho.Kino.Labels/
      end

      widget = Labels.new(id: :l, run: "sent")
      train("sent", x, y(x), classes("sent"))
      assert %{waiting: text} = shows(widget, :l)
      assert text =~ ~r/these are one answer for each row.*Tycho.Kino.Confusion/
    end

    test "they are logits or probabilities, and as many as the labels" do
      x = x(20)
      me = self()
      :telemetry.attach(:labels_sent, Tycho.event(), fn _, _, m, _ -> send(me, m) end, nil)
      logits = Nx.multiply(x, 3) |> Nx.indexed_put(Nx.tensor([[0, 0]]), Nx.tensor([:nan]))
      Predictions.emit(logits, several(x), run: "sent", epoch: 0)
      assert_received %{type: :predictions} = event
      sent = Predictions.from_event!(event)
      assert sent.task == :labels and sent.y == Nx.as_type(several(x), :u8)
      [first | rest] = Nx.to_flat_list(sent.outputs)
      assert first == :nan

      for {a, b} <- Enum.zip(rest, tl(Nx.to_flat_list(Nx.sigmoid(logits)))),
          do: assert_in_delta(a, b, 1.0e-6)

      # One label in every row, as it was said.
      one = Nx.equal(Nx.new_axis(Nx.argmax(x, axis: 1), 1), Nx.tensor([0, 1, 2]))
      Predictions.emit(logits, one, run: "sent", epoch: 0, task: :labels)
      assert_received %{predictions: %{task: "labels"}}
      :telemetry.detach(:labels_sent)

      assert_raise ArgumentError, ~r/an output for each label/, fn ->
        Predictions.emit(logits[[.., 0..1]], several(x), run: "sent")
      end

      assert_raise ArgumentError, ~r/2 names/, fn ->
        Predictions.emit(logits, several(x), run: "sent", classes: ["a", "b"])
      end
    end

    @tag :tmp_dir
    test "the recording, its report and the diagnosis have them", %{tmp_dir: dir} do
      path = Path.join(dir, "labels.tycho")
      recorder = Tycho.Recorder.start(path, id: :labels_rec, run: "sent")
      x = x(400)
      train("sent", x, nil, labels("sent", classes: @genres, inputs: x))
      Tycho.Recorder.stop(recorder)

      assert [_, _, last] = Predictions.read(path)
      assert last.task == :labels and Nx.shape(last.y) == {400, 3}
      assert Tycho.Labels.measure(last.outputs, last.y).average_precision > 0.99

      [run] = Tycho.Runs.list(path)
      # What takes one answer a row is not opened.
      ours = ~w(confusion calibration threshold regression slices examples labels)a
      assert Enum.filter(Tycho.Run.analyses(run), &(&1 in ours)) == [:labels]

      Tycho.Report.write(run, Path.join(dir, "r.html"))
      html = File.read!(Path.join(dir, "r.html"))
      assert html =~ "<h2>Labels</h2>" and html =~ "1 label never answered"
      assert html =~ "comedy"

      found = Tycho.Diagnosis.run(run)
      assert inspect(found, limit: :infinity) =~ "war: no row gets to the threshold"
    end
  end

  describe "the copies of a model" do
    alias Tycho.Kino.Anomaly

    # The second column does not follow the first in the last ten rows.
    defp tied(n) do
      z = x(n)[[.., 0..0]]
      {e, _} = Nx.Random.normal(Nx.Random.key(8), 0.0, 0.1, shape: {n, 3})
      flip = Nx.select(Nx.less(Nx.iota({n, 1}), n - 10), 1, -1)
      Nx.concatenate([z, Nx.multiply(z, flip), z], axis: 1) |> Nx.add(e)
    end

    defp odd(n), do: List.duplicate(0, n - 10) ++ List.duplicate(1, 10)

    # What the three have in common, a bit more of it at each epoch.
    defp copy(x, e),
      do:
        x
        |> Nx.mean(axes: [1], keep_axes: true)
        |> Nx.broadcast({Nx.axis_size(x, 0), 3})
        |> Nx.multiply((e + 1) / 3)

    defp copies(run, opts \\ []) do
      fn x, _, e ->
        shuffled = x |> Tycho.Anomaly.shuffle() |> copy(e)
        more = [run: run, epoch: e, task: :copies, shuffled: shuffled]
        Predictions.emit(copy(x, e), x, more ++ opts)
      end
    end

    test "the panel shows without the model what it does with it" do
      x = tied(300)
      model = fn %{e: e}, x -> copy(x, Nx.to_number(e)) end
      known = [anomalies: odd(300), features: @names]
      with_it = Anomaly.new(model, x, [id: :with_it, run: "sent", recall: 0.8] ++ known)
      sent = Anomaly.new(id: :sent, run: "sent", recall: 0.8)
      assert %{waiting: "Waiting for the copies" <> _} = connect(sent)

      train("sent", x, nil, copies("sent", known))
      expected = shows(with_it, :with_it)
      {times, got} = Map.pop(shows(sent, :sent), :sent)
      assert times == 1 and length(got.epochs) == 3
      assert got.there == 10 and List.last(got.epochs).metrics.auc > 0.9
      assert Enum.sort(Enum.map(got.last.columns, & &1.name)) == Enum.sort(@names)
      assert Map.delete(got, :linked) == Map.delete(expected, :linked)
    end

    test "one opened late, other rows, and an epoch that is no number" do
      x = tied(60)
      late = Anomaly.new(id: :late, run: "sent")
      train("sent", x, nil, copies("sent"), 2..3)
      train("sent", tied(80), nil, copies("sent"), 0..1)
      data = shows(late, :late)
      assert {data.n, data.there, Enum.map(data.epochs, & &1.epoch)} == {80, nil, [0, 1]}

      late = Anomaly.new(id: :late, run: "sent")

      train("sent", x, nil, fn x, _, e ->
        Predictions.emit(Nx.multiply(x, Nx.Constants.nan()), x,
          run: "sent",
          epoch: e,
          task: :copies
        )
      end)

      data = shows(late, :late)
      assert Enum.map(data.epochs, & &1.metrics.error) == [nil, nil, nil]
      assert [%{id: :not_numbers}] = data.last.findings
    end

    test "it says why there is nothing to see" do
      x = tied(60)
      widget = Anomaly.new(id: :a, run: "sent", recall: 0.8)
      train("sent", x, nil, copies("sent"))
      assert %{waiting: text} = shows(widget, :a)
      assert text =~ ~r/recall/

      widget = Anomaly.new(id: :a, run: "sent")
      train("sent", x, y(x), classes("sent"))
      assert %{waiting: text} = shows(widget, :a)
      assert text =~ ~r/these are answers.*takes the copies/

      for {module, id} <- [
            {Confusion, :c},
            {Slices, :s},
            {Regression, :r},
            {Tycho.Kino.Labels, :l}
          ] do
        widget = module.new(id: id, run: "sent")
        train("sent", x, nil, copies("sent"))
        assert %{waiting: text} = shows(widget, id)
        assert text =~ ~r/these are the copies.*Tycho.Kino.Anomaly/
      end

      widget = Anomaly.new(id: :a, run: "sent")
      train("sent", x, nil, fn _, _, _ -> :ok end)
      assert %{waiting: "sent ended, and sent no copies" <> _} = shows(widget, :a)
    end

    @tag :tmp_dir
    test "the recording, its report and the diagnosis have them", %{tmp_dir: dir} do
      path = Path.join(dir, "copies.tycho")
      recorder = Tycho.Recorder.start(path, id: :copies_rec, run: "sent")
      x = tied(300)
      # A model that says nothing but zeros.
      zeros = Nx.broadcast(0.0, {300, 3})
      known = [anomalies: odd(300), features: @names, task: :copies, run: "sent"]
      train("sent", x, nil, fn x, _, e -> Predictions.emit(zeros, x, [epoch: e] ++ known) end)
      Tycho.Recorder.stop(recorder)

      assert [_, _, last] = Predictions.read(path)
      assert last.task == :copies and last.features == @names
      whole = Tycho.Anomaly.measure(zeros, x, anomalies: odd(300))
      assert_in_delta Tycho.Anomaly.measure(last).auc, whole.auc, 1.0e-9

      [run] = Tycho.Runs.list(path)
      ours = ~w(confusion calibration threshold regression slices examples labels anomaly)a
      assert Enum.filter(Tycho.Run.analyses(run), &(&1 in ours)) == [:anomaly]

      Tycho.Report.write(run, Path.join(dir, "r.html"))
      html = File.read!(Path.join(dir, "r.html"))
      assert html =~ "<h2>Rows not like the others</h2>"
      assert html =~ "height" and html =~ "The copies are no better than the mean"

      found = Tycho.Diagnosis.run(run)
      assert inspect(found, limit: :infinity) =~ "The copies are no better than the mean"
    end
  end

  describe "an answer for each position" do
    # Masks of three classes, the last one rare, with some pixels that have none.
    defp masks do
      key = Nx.Random.key(5)
      {at, key} = Nx.Random.uniform(key, shape: {8, 40, 50})
      y = Nx.select(Nx.less(at, 0.7), 0, Nx.select(Nx.less(at, 0.99), 1, 2))
      y = Nx.put_slice(y, [0, 0, 0], Nx.broadcast(255, {1, 10, 50}))
      {scores, _} = Nx.Random.normal(key, shape: {8, 40, 50, 3})
      right = y |> Nx.new_axis(-1) |> Nx.equal(Nx.tensor([0, 1, 2]))
      {y, Nx.add(scores, right)}
    end

    test "all of them are counted" do
      {y, scores} = masks()
      found = Predictions.measure(scores, y)
      pairs = Enum.zip(Nx.to_flat_list(y), scores |> Nx.argmax(axis: -1) |> Nx.to_flat_list())
      pairs = for {c, s} <- pairs, c != 255, do: {c, s}
      assert found.count == length(pairs) and found.count == 15_500
      assert_in_delta found.accuracy, Enum.count(pairs, fn {c, s} -> c == s end) / 15_500, 1.0e-9

      for c <- 0..2 do
        both = Enum.count(pairs, &(&1 == {c, c}))
        either = Enum.count(pairs, fn {a, b} -> a == c or b == c end)
        assert_in_delta Enum.at(found.classes, c).iou, both / either, 1.0e-9
      end

      assert_in_delta found.iou, Enum.sum(for(c <- found.classes, do: c.iou)) / 3, 1.0e-9

      # One-hot, where a pixel without a class is a row of zeros.
      hot = y |> Nx.new_axis(-1) |> Nx.equal(Nx.tensor([0, 1, 2]))
      assert Predictions.measure(scores, hot) == found
      # One answer per row.
      rows = Predictions.measure(Nx.tensor([[0.9, 0.1], [0.2, 0.8], [0.6, 0.4]]), [0, 1, 1])
      assert_in_delta rows.accuracy, 2 / 3, 1.0e-9
    end

    test "an answer with a NaN in it is never right" do
      nan = Nx.broadcast(Nx.Constants.nan(), {2, 4, 4, 3})

      for c <- 0..2,
          do: assert(Predictions.measure(nan, Nx.broadcast(c, {2, 4, 4})).accuracy == 0)
    end

    test "some are sent, with the rare class, the same at every epoch" do
      {y, scores} = masks()
      me = self()
      Tycho.listen(:positions_sent, fn _, meta -> send(me, meta) end)
      for e <- 0..1, do: Predictions.emit(Nx.multiply(scores, e + 1), y, run: "seg", epoch: e)
      Tycho.stop(:positions_sent)
      assert_received %{type: :predictions, epoch: 0} = first
      assert_received %{type: :predictions, epoch: 1} = second
      [first, second] = Enum.map([first, second], &Predictions.from_event!/1)
      assert first.index == second.index and first.rows == 16_000
      assert first.index == Enum.uniq(first.index)

      assert Nx.to_flat_list(first.y) ==
               y |> Nx.flatten() |> Nx.take(Nx.tensor(first.index)) |> Nx.to_flat_list()

      counts = first.y |> Nx.to_flat_list() |> Enum.frequencies()
      assert length(first.index) >= 2000 and counts[2] > 60 and counts[255] == nil
      # Of all of the columns, about as many of each.
      columns = first.index |> Enum.frequencies_by(&rem(&1, 50)) |> Map.values()
      assert length(columns) == 50 and Enum.max(columns) < 2 * length(first.index) / 50
    end
  end

  test "what is not a prediction for each row is refused" do
    refused = fn message, outputs, y, opts ->
      assert_raise ArgumentError, message, fn -> Predictions.emit(outputs, y, opts) end
    end

    refused.(~r/3 rows/, Nx.iota({3, 2}), Nx.tensor([0, 1]), [])
    refused.(~r/the classes come last/, Nx.iota({2, 3, 4, 4}), Nx.tensor([0, 1]), [])
    masks = Nx.broadcast(0, {2, 3, 4})
    refused.(~r/index: is of the rows/, Nx.iota({2, 3, 4, 4}), masks, index: [0, 1])
    refused.(~r/a class is 9, and the model gives 4/, Nx.iota({2, 3, 4, 4}), Nx.add(masks, 9), [])
    refused.(~r/no position has a class/, Nx.iota({2, 3, 4, 4}), Nx.add(masks, 255), [])
    refused.(~r/not whole/, Nx.iota({2, 3, 4, 4}), Nx.add(masks, 0.5), [])
    refused.(~r/One answer per pixel/, Nx.iota({2, 3, 4, 4}), masks, task: :regression)
    refused.(~r/task:/, Nx.iota({2, 2}), Nx.tensor([0, 1]), task: :numbers)
    refused.(~r/one number for each row/, Nx.iota({2, 2}), Nx.tensor([0, 1]), task: :regression)
    refused.(~r/index:/, Nx.iota({2, 2}), Nx.tensor([0, 1]), index: [1])
  end
end
