defmodule Tycho.PythonTest do
  use ExUnit.Case, async: false

  @moduletag :python
  @moduletag :tmp_dir

  import Kino.Test, only: [connect: 1, configure_livebook_bridge: 1]

  alias Tycho.{Control, Python, Remote}

  setup :configure_livebook_bridge

  # A training in Python, writing a recording: steps until stopped (or 400 of them).
  @training """
  import sys, time
  sys.path.insert(0, sys.argv[1])
  import tycho

  class Optimizer:
      param_groups = [{"lr": 0.01}]

  run = tycho.Run("py", path=sys.argv[2], every=2, hyperparams={"layers": 2},
                  modes={"val_moves": "min"}, git=False)
  run.start(epochs=4, steps_per_epoch=50, optimizer=Optimizer())
  stop = False
  for epoch in range(4):
      for step in range(50):
          time.sleep(0.01)
          if not run.step(loss=1.0 / (epoch * 50 + step + 1)):
              stop = True
              break
      run.epoch(val_loss=0.5 / (epoch + 1))
      if stop:
          break
  run.done()
  print(Optimizer.param_groups[0]["lr"])
  """

  defp eventually(fun, tries \\ 100) do
    cond do
      fun.() -> :ok
      tries == 0 -> flunk("never happened")
      true -> Process.sleep(50) && eventually(fun, tries - 1)
    end
  end

  defp python(args) do
    exe = Application.fetch_env!(:tycho, :python)
    System.cmd(exe, args, stderr_to_stdout: true)
  end

  setup do
    test = self()
    Tycho.listen(:python_test, fn m, meta -> send(test, {:event, m, meta}) end)
    on_exit(fn -> Tycho.stop(:python_test) end)
    :ok
  end

  test "a recording written in Python, followed here; its Stop and learning rate go back",
       %{tmp_dir: dir} do
    path = Path.join(dir, "py.tycho")
    script = Path.join(dir, "train.py")
    File.write!(script, @training)
    task = Task.async(fn -> python([script, Python.path(), path]) end)

    tail = Remote.tail(path, poll: 30, id: :python_tail, from: :start)
    assert_receive {:event, _, %{type: :start, run: "py", remote: _} = start}, 10_000
    assert start.epochs == 4 and start.iterations == 50 and start.learning_rate == 0.01
    assert start.hyperparams == %{"layers" => 2}
    assert Tycho.Metric.of_event(start) == %{"validation_moves" => :min}

    assert_receive {:event, %{"loss" => loss}, %{type: :step, run: "py", step: 2}}, 5000
    assert_in_delta loss, 0.75, 1.0e-9
    assert_receive {:event, m, %{type: :epoch, run: "py", epoch: 0}}, 10_000
    assert m["validation_loss"] == 0.5 and is_float(m["loss"])

    Control.change("py", {:learning_rate_by, 0.5})
    assert_receive {:event, _, %{type: :change, change: :learning_rate, value: 0.005}}, 5000
    Control.request("py", :stop)

    assert {out, 0} = Task.await(task, 20_000)
    assert String.trim(out) == "0.005"
    assert_receive {:event, _, %{type: :done, run: "py", status: :halted}}, 5000
    Remote.stop(tail)

    # Read back as any recording.
    [run] = Tycho.Runs.list(dir)
    assert run.name == "py" and run.status == :halted and run.epochs >= 1
    assert %DateTime{} = run.started_at
    assert run.versions["python"] =~ ~r/^3\./
    assert :changes in run.has
    assert Tycho.Report.html(path) =~ "tv-report"
    Control.reset("py")
  end

  # What it measures: its time, its layers (PyTorch is not needed here: what they give is),
  # and how often the most common class is right.
  @measured """
  import sys, time
  sys.path.insert(0, sys.argv[1])
  import tycho

  class Layers:
      step, marks = 0, []
      def first_nan(self):
          pass
      def take(self):
          from tycho.layers import _distribution
          of = _distribution([(4, [0.0, 0.25, -1.0, 1.0] + [i / 50 - 1 for i in range(101)])])
          return [{"name": "0 (Linear)", "gradient": 1e-9, "weight": 2.0, "update": 0.1, "weights": of},
                  {"name": "2 (Linear)", "gradient": 1.0, "weight": 1.0, "update": None, "weights": of}], ["1 (Linear)"]
      def close(self):
          pass

  def loader():
      for i in range(5):
          time.sleep(0.02)
          yield [[0.0]] * 8

  run = tycho.Run("measured", path=sys.argv[2], every=2, git=False)
  run.start(epochs=3, validation_labels=[0] * 97 + [1] * 13)
  run._layers = Layers()
  for epoch in range(3):
      for batch in run.data(loader()):
          run.step(loss=1.0, batch=batch)
      run.epoch(val_loss=[1.0] * 60, val_acc=97 / 110)
  run.done()
  """

  test "its time, its layers and its most common class reach the panels", %{tmp_dir: dir} do
    path = Path.join(dir, "measured.tycho")
    script = Path.join(dir, "measured.py")
    File.write!(script, @measured)
    tail = Remote.tail(path, poll: 30, id: :python_measured, from: :start)
    assert {_, 0} = python([script, Python.path(), path])
    assert_receive {:event, _, %{type: :done, run: "measured"}}, 10_000
    Remote.stop(tail)

    [run] = Tycho.Runs.list(dir)
    analyses = Tycho.Run.analyses(run)
    assert :performance in analyses and :gradient_flow in analyses and :histograms in analyses

    events = Tycho.Recorder.read(path)

    alerts =
      events
      |> Enum.reduce(Tycho.Health.new(), &Tycho.Health.observe(&2, &1.measurements, &1.metadata))
      |> Tycho.Health.alerts()
      |> Enum.map(& &1.id)

    assert "one_class" in alerts and "vanishing" in alerts

    perf =
      events
      |> Enum.reduce(Tycho.Performance.new(), &Tycho.Performance.observe(&2, &1.metadata))
      |> Tycho.Performance.summary()

    assert %{split: true, findings: [%{id: "data", hint: hint} | _]} = perf
    assert hint =~ "num_workers"

    html = Tycho.Report.html(path)
    assert html =~ "Gradient flow" and html =~ "Performance" and html =~ "Distributions"
  end

  # A model of two classes that is wrong where the second column is above 1, and one of numbers.
  @predicted """
  import sys, random
  sys.path.insert(0, sys.argv[1])
  import tycho

  random.seed(0)
  x = [[random.gauss(0, 1), random.gauss(0, 1)] for _ in range(600)]
  y = [int(a > 0) for a, _ in x]
  for name in ("classes", "numbers"):
      run = tycho.Run(name, path=sys.argv[2], git=False)
      run.start(epochs=3)
      for epoch in range(3):
          said = [(-a if b > 1 else a) * (epoch + 1) for a, b in x]
          kind = {"logits": said, "classes": ["no", "yes"]} if name == "classes" else {"values": said}
          target = y if name == "classes" else [a for a, _ in x]
          run.predictions(target, inputs=x, features=["age", "income"], **kind)
          run.epoch(loss=1.0 / (epoch + 1))
      run.done()
  """

  test "its predictions reach the panels, as it trains and from its recording", %{tmp_dir: dir} do
    alias Tycho.Kino, as: K
    path = Path.join(dir, "predicted.tycho")
    script = Path.join(dir, "predicted.py")
    File.write!(script, @predicted)

    widgets = [
      confusion: K.Confusion.new(id: :py_confusion, run: "classes"),
      threshold: K.Threshold.new(id: :py_threshold, run: "classes"),
      slices: K.Slices.new(id: :py_slices, run: "classes"),
      examples: K.Examples.new(id: :py_examples, run: "classes"),
      regression: K.Regression.new(id: :py_regression, run: "numbers")
    ]

    tail = Remote.tail(path, poll: 30, id: :python_predicted, from: :start)
    assert {_, 0} = python([script, Python.path(), path])
    assert_receive {:event, _, %{type: :done, run: "numbers"}}, 10_000
    Remote.stop(tail)
    Process.sleep(500)
    shows = Map.new(widgets, fn {kind, w} -> {kind, connect(w)} end)
    for {kind, _} <- widgets, do: Tycho.stop(:"py_#{kind}")

    assert %{opts: %{classes: ["no", "yes"], inputs: ["age", "income"]}, history: [_, _, _]} =
             shows.confusion

    assert shows.threshold.sent == 1 and shows.regression.sent == 1
    assert inspect(shows.slices, limit: :infinity) =~ "income ≥"
    assert shows.examples.n == 600 and length(shows.examples.columns) == 3

    [classes, numbers] = path |> Tycho.Runs.list() |> Enum.sort_by(& &1.name)
    assert classes.metrics["validation_accuracy"] > 0.7

    assert [:confusion, :calibration, :threshold, :slices, :examples] --
             Tycho.Run.analyses(classes) == []

    assert [:regression, :slices] -- Tycho.Run.analyses(numbers) == []
    assert Tycho.Report.html(classes) =~ "The errors concentrate where income"

    assert [_, _, %{epoch: 2, features: ["age", "income"]}] =
             Tycho.Predictions.read(path, run: "numbers")
  end

  @copied """
  import sys
  sys.path.insert(0, sys.argv[1])
  import numpy, tycho

  x = numpy.fromfile(sys.argv[3], "<f4").reshape(-1, 4)
  odd = numpy.fromfile(sys.argv[3] + ".y", "u1")
  run = tycho.Run("copies", path=sys.argv[2], git=False)
  for epoch in range(3):
      model = lambda x: x * (epoch + 1) / 4
      run.copies(x, model, anomalies=odd, features=["a", "b", "c", "d"], samples=900)
      run.epoch(validation_loss=1.0)
  run.done()
  """

  test "the copies of an autoencoder in Python are measured as those made here", %{tmp_dir: dir} do
    # NumPy is not a dependency of the package, and may not be there.
    if match?({_, 0}, python(["-c", "import numpy"])) do
      [path, script, rows] = for f <- ~w(copies.tycho train.py rows), do: Path.join(dir, f)
      File.write!(script, @copied)
      {x, _} = Nx.Random.normal(Nx.Random.key(2), shape: {2000, 4})
      odd = for i <- 0..1999, do: if(rem(i, 16) == 0, do: 1, else: 0)
      x = Nx.multiply(x, Nx.add(1, Nx.new_axis(Nx.tensor(odd), 1)))
      File.write!(rows, Nx.to_binary(x))
      File.write!(rows <> ".y", :binary.list_to_bin(odd))
      assert {"", 0} = python([script, Python.path(), path, rows])

      assert [_, _, last] = Tycho.Predictions.read(path)
      assert last.features == ~w(a b c d) and last.rows == 2000 and length(last.index) == 900
      some = &Nx.take(&1, Nx.tensor(last.index))
      {theirs, odds} = {some.(x), Nx.to_flat_list(some.(Nx.tensor(odd)))}
      copies = Nx.multiply(theirs, 0.75)
      seen = Tycho.Anomaly.measure(last, recall: 0.8)
      here = Tycho.Anomaly.measure(copies, theirs, anomalies: odds, recall: 0.8)

      for key <- ~w(n there found alarms missed flagged)a, do: assert(seen[key] == here[key])

      for key <- ~w(error copied auc average_precision threshold)a,
          do: assert_in_delta(seen[key], here[key], 1.0e-5)

      assert_in_delta seen.by_mean.auc, here.by_mean.auc, 1.0e-6
      assert_in_delta seen.shuffled.auc, seen.shuffled.by_mean, 1.0e-3
      rows = &for(r <- Tycho.Anomaly.rows(&1, &2, &3), do: r.row)
      ours = rows.(copies, theirs, anomalies: odds)
      assert rows.(last, [], []) == Enum.map(ours, &Enum.at(last.index, &1))

      [run] = Tycho.Runs.list(path)
      whole = Tycho.Anomaly.measure(Nx.multiply(x, 0.75), x, anomalies: odd)
      assert_in_delta run.metrics["validation_auc"], whole.auc, 1.0e-6
      ap = run.metrics["validation_average_precision"]
      assert_in_delta ap, whole.average_precision, 1.0e-6
      assert :anomaly in Tycho.Run.analyses(run)
      assert Tycho.Report.html(run) =~ "Rows not like the others"
    end
  end

  @generated """
  import sys
  sys.path.insert(0, sys.argv[1])
  import tycho

  run = tycho.Run("writer", path=sys.argv[2], git=False, every=1)
  run.start(epochs=4)
  for epoch in range(4):
      run.step(d_loss=1.0, g_loss=float(epoch))
      run.samples(["the"] * 5, inputs=list("abcde"), expected=["the", "a", "a", "a", "a"])
      run.epoch()
  run.done()
  """

  test "what a model generates is shown, read back and checked", %{tmp_dir: dir} do
    path = Path.join(dir, "generated.tycho")
    script = Path.join(dir, "generated.py")
    File.write!(script, @generated)
    assert {_, 0} = python([script, Python.path(), path])

    assert [_, _, _, %{epoch: 3, step: 4, outputs: ["the" | _], inputs: ["a" | _]}] =
             Tycho.Samples.read(path)

    [run] = Tycho.Runs.list(path)
    assert :samples in Tycho.Run.analyses(run)
    assert run.metrics == %{"d_loss" => 1.0, "g_loss" => 3.0}
    assert alike = Enum.find(Tycho.diagnose(run).findings, &(&1.title =~ "all alike"))
    assert alike.detail =~ "Of the 5 texts made at step 4 (epoch 4), all are the same"
    assert Tycho.Report.html(run) =~ "What it produces"
  end

  # The examples of a training seen from Python: 6 of them, 3 classes, 5 epochs. Example
  # 0 is learned at once; 1 late; 2 is forgotten; 3 never learned; 4 always predicted as
  # another class with confidence (a wrong label); 5 is given as logits.
  @examples """
  import sys, json
  sys.path.insert(0, sys.argv[1])
  import tycho

  run = tycho.Run("pyex", path=sys.argv[2], git=False)
  run.start(epochs=5)
  tables = json.loads(sys.argv[3])
  for epoch, probs in enumerate(tables):
      run.examples([0, 1, 2, 1, [0, 0, 1], 2], probs=probs, index=[10, 11, 12, 13, 14, 15])
      run.epoch(loss=1.0 / (epoch + 1))
  run.done()
  """

  test "examples seen from Python are sorted as those predicted here", %{tmp_dir: dir} do
    path = Path.join(dir, "ex.tycho")
    script = Path.join(dir, "examples.py")
    File.write!(script, @examples)

    # One table of probabilities per epoch: rows are examples, columns classes.
    tables =
      for e <- 0..4 do
        late = if e >= 3, do: [0.1, 0.8, 0.1], else: [0.6, 0.3, 0.1]
        forgotten = if e < 3, do: [0.1, 0.1, 0.8], else: [0.7, 0.2, 0.1]

        [
          [0.9, 0.05, 0.05],
          late,
          forgotten,
          [0.4, 0.25, 0.35],
          [0.85, 0.1, 0.05],
          [0.2, 0.3, 0.5]
        ]
      end

    assert {_, 0} = python([script, Python.path(), path, inspect(tables, limit: :infinity)])

    tracker = Tycho.Examples.track(run: "pyex", id: :python_examples)
    widget = Tycho.Kino.Examples.new(run: "pyex", id: :python_examples_widget)
    Tycho.replay(path)

    result = Tycho.Examples.result(tracker)
    by_index = Map.new(result.examples, &{&1.index, &1})
    assert by_index[10].category == :easy
    assert by_index[11].category == :learned and by_index[11].learned_at == 3
    assert by_index[12].category == :forgotten
    assert by_index[13].category == :never_learned
    assert by_index[14].category == :mislabeled
    assert result.epochs == [0, 1, 2, 3, 4]

    # The same as predicting them here.
    labels = [0, 1, 2, 1, 2, 2]

    here =
      tables
      |> Enum.with_index()
      |> Enum.map(fn {t, e} ->
        Tycho.Examples.observe(Nx.tensor(t), labels) |> Map.put(:epoch, e)
      end)
      |> Tycho.Examples.analyze(labels, [10, 11, 12, 13, 14, 15])

    for {a, b} <- Enum.zip(result.examples, here.examples) do
      assert a.category == b.category and a.forgets == b.forgets
      assert_in_delta a.aum, b.aum, 1.0e-5
    end

    Process.sleep(400)
    assert %{n: 6, indices: [10 | _], labels: ^labels, stats: %{epochs: 5}} = connect(widget)

    Tycho.Examples.stop(tracker)
    Tycho.stop(:python_examples_widget)
  end

  # A line fitted by SGD in plain Python; after epoch 1, what if the learning rate had
  # been 5 times higher? Three pairs of branches, 2 epochs each.
  @what_if """
  import sys, random
  sys.path.insert(0, sys.argv[1])
  import tycho

  random.seed(0)
  data = [(x / 50, 3 * x / 50 + 1 + random.gauss(0, 0.3)) for x in range(-100, 100)]
  validation = [(x / 10, 3 * x / 10 + 1) for x in range(-10, 10)]

  class Line:
      w, b = 0.0, 0.0
      def state_dict(self): return {"w": self.w, "b": self.b}
      def load_state_dict(self, d): self.w, self.b = d["w"], d["b"]
      def loss(self, rows): return sum((self.w * x + self.b - y) ** 2 for x, y in rows) / len(rows)

  class Sgd:
      def __init__(self, lr): self.param_groups = [{"lr": lr}]
      def state_dict(self): return {"param_groups": [dict(g) for g in self.param_groups]}
      def load_state_dict(self, d): self.param_groups = [dict(g) for g in d["param_groups"]]

  model, opt = Line(), Sgd(0.01)

  def epoch(run):
      order = list(data)
      random.shuffle(order)
      for i in range(0, len(order), 20):
          batch = order[i:i + 20]
          gw = sum(2 * (model.w * x + model.b - y) * x for x, y in batch) / len(batch)
          gb = sum(2 * (model.w * x + model.b - y) for x, y in batch) / len(batch)
          lr = opt.param_groups[0]["lr"]
          model.w, model.b = model.w - lr * gw, model.b - lr * gb
          if not run.step(loss=model.loss(batch)):
              break
      return {"validation_loss": model.loss(validation)}

  run = tycho.Run("pywi", path=sys.argv[2], every=5, git=False)
  run.start(epochs=4, steps_per_epoch=10, optimizer=opt)
  for e in range(4):
      run.epoch(**epoch(run))
      if e == 1:
          r = run.what_if({"learning_rate": 0.05}, epoch, {"model": model, "optimizer": opt})
          print(r["diff"])
  run.done()
  """

  test "what if, from Python: followed live, and read from its recording", %{tmp_dir: dir} do
    path = Path.join(dir, "wi.tycho")
    script = Path.join(dir, "what_if.py")
    File.write!(script, @what_if)

    follower = Tycho.WhatIf.follow(run: "pywi", id: :python_what_if)
    widget = Tycho.Kino.WhatIf.new(run: "pywi", id: :python_what_if_widget)
    tail = Remote.tail(path, poll: 30, id: :python_what_if_tail, from: :start)

    assert {out, 0} = python([script, Python.path(), path])
    diff = out |> String.trim() |> String.to_float()

    assert_receive {:event, _, %{type: :findings, source: "what_if", run: "pywi"} = found},
                   10_000

    assert [%{id: "what_if_1", level: "good"}] = found.findings

    r = Tycho.WhatIf.await(follower, 1, 5_000)
    assert r.status == :done and r.verdict == :helped and r.n == 3
    assert r.label == "learning_rate=0.05" and r.epoch == 1 and r.reached == 3
    assert r.metric == "validation_loss" and r.spread > 0
    assert_in_delta r.diff, diff, 1.0e-9
    assert r.text =~ "lowered the validation loss"
    # A higher learning rate: no short-horizon warning, only the horizon's.
    assert [horizon] = r.warnings
    assert horizon =~ "not at the end of the training"
    assert [%{status: :done}] = Tycho.WhatIf.experiments(follower)

    # The widget, without the buttons that ask.
    Process.sleep(700)
    assert %{source: "events", changes: [], experiments: [e]} = connect(widget)
    assert e.verdict == "helped" and length(e.pairs) == 3

    # Afterwards, from the recording; the training and its six branches, one session.
    assert [recorded] = Tycho.WhatIf.recorded(path)

    assert Map.take(recorded, [:verdict, :diff, :interval]) ==
             Map.take(r, [:verdict, :diff, :interval])

    assert [] = Tycho.WhatIf.recorded(path, run: "other")

    runs = Tycho.Runs.list(path)
    assert length(runs) == 7 and length(Enum.uniq_by(runs, & &1.session)) == 1
    assert [base] = Enum.filter(runs, &(&1.name == "pywi"))
    assert base.status == :completed and base.epochs == 4
    assert Enum.count(runs, &match?(%{forked_from: %{run: "pywi", epoch: 1}}, &1)) == 6

    # Without train= and state=, it is asked where it trains.
    assert_raise ArgumentError, ~r/is not training/, fn ->
      Tycho.WhatIf.ask(follower, learning_rate: 1.0)
    end

    assert_raise ArgumentError, ~r/needs the weights/, fn ->
      Tycho.WhatIf.examples(follower, 1, nil, nil, nil)
    end

    Remote.stop(tail)
    Tycho.WhatIf.stop(follower)
    Tycho.stop({Tycho.Kino.WhatIf, "pywi"})
    Tycho.stop(:python_what_if_widget)
  end

  # A training that branches itself when asked from here (train= and state=).
  @asked String.replace(
           @what_if,
           ~S"""
           run = tycho.Run("pywi", path=sys.argv[2], every=5, git=False)
           run.start(epochs=4, steps_per_epoch=10, optimizer=opt)
           for e in range(4):
               run.epoch(**epoch(run))
               if e == 1:
                   r = run.what_if({"learning_rate": 0.05}, epoch, {"model": model, "optimizer": opt})
                   print(r["diff"])
           run.done()
           """,
           ~S"""
           import time

           def slow(run):
               time.sleep(0.1)  # time to ask, between two epochs
               return epoch(run)

           run = tycho.Run("pyask", path=sys.argv[2], every=5, git=False)
           run.start(epochs=16, steps_per_epoch=10, optimizer=opt, train=slow,
                     state={"model": model, "optimizer": opt})
           for e in range(16):
               if not run.epoch(**slow(run)):
                   break
           run.done()
           print(opt.param_groups[0]["lr"], sorted(run.change.items()))
           """
         )

  test "what if, asked from here of a training in Python, and continued with",
       %{tmp_dir: dir} do
    assert @asked =~ "pyask"
    path = Path.join(dir, "asked.tycho")
    script = Path.join(dir, "asked.py")
    File.write!(script, @asked)

    follower = Tycho.WhatIf.follow(run: "pyask", id: :python_asked)

    widget =
      Tycho.Kino.WhatIf.new(
        run: "pyask",
        changes: [[learning_rate: 0.05], [lr: 0.001]],
        id: :python_asked_widget
      )

    tail = Remote.tail(path, poll: 30, id: :python_asked_tail, from: :start)
    training = Task.async(fn -> python([script, Python.path(), path]) end)

    assert_receive {:event, _, %{type: :start, run: "pyask", branchable: true}}, 10_000

    # Asked from code: it waits for the end of an epoch, under its ref.
    asked = Tycho.WhatIf.ask(follower, [learning_rate: 0.05], seeds: 3)
    assert %{id: 1, treatment: [], placebo: [], asked: ref} = asked
    assert is_binary(ref)

    # And from the widget, whose own follower also numbers it 1: the training gives it 2.
    eventually(fn -> connect(widget).askable end)

    assert %{askable: true, changes: ["learning_rate=0.05", "learning_rate=0.001"]} =
             connect(widget)

    Kino.Test.push_event(widget, "ask", %{"change" => 1, "epochs" => 1, "seeds" => 2})

    r = Tycho.WhatIf.await(follower, asked, 30_000)
    assert r.status == :done and r.verdict == :helped and r.n == 3 and r.asked == ref
    assert r.id == 1 and r.label == "learning_rate=0.05" and r.epoch != nil

    eventually(fn -> length(Tycho.WhatIf.experiments(follower)) == 2 end)
    lower = Tycho.WhatIf.await(follower, 2, 30_000)
    assert lower.label == "learning_rate=0.001" and lower.n == 2 and lower.epochs == 1

    # Continue with it, from the widget: the training itself goes on with the change.
    Kino.Test.push_event(widget, "continue", %{"id" => 1})

    assert_receive {:event, _, %{type: :change, run: "pyask", change: :adopt} = adopt},
                   10_000

    assert adopt.value == "learning_rate=0.05" and adopt.experiment == 1

    # Too late for epoch 0: the training says why.
    late = Tycho.WhatIf.ask(follower, [learning_rate: 0.02], at: 0)
    assert {:ok, {out, 0}} = Task.yield(training, 60_000)
    assert out =~ "0.05 [('learning_rate', 0.05)]"

    missed = Tycho.WhatIf.await(follower, late, 5_000)
    assert missed.status == :missed and missed.error =~ "epoch 0 had ended"
    assert missed.text =~ "pyask did not run it: epoch 0 had ended"

    Process.sleep(700)
    payload = connect(widget)
    assert [%{id: 1, adopted: true}, %{id: 2, adopted: false} | _] = payload.experiments

    assert_raise ArgumentError, ~r/is not training/, fn ->
      Tycho.WhatIf.ask(follower, learning_rate: 1.0)
    end

    Remote.stop(tail)
    Tycho.WhatIf.stop(follower)
    Tycho.stop(:python_asked_widget)
  end

  # A training whose loss jumps at step 30, with the flight recorder: it prints the step
  # it was paused at (the step that took longest).
  @spikes """
  import sys, time
  sys.path.insert(0, sys.argv[1])
  import tycho

  run = tycho.Run("pyspike", path=sys.argv[2], git=False)
  run.start(epochs=2, steps_per_epoch=40, flight=True)
  took = {}
  for epoch in range(2):
      for step in range(40):
          i = epoch * 40 + step + 1
          began = time.monotonic()
          run.step(loss=9.0 if i == 30 else 1.0 + (i % 3) / 10)
          took[i] = time.monotonic() - began
          time.sleep(0.01)
      run.epoch()
  run.done()
  print(max(took, key=took.get))
  """

  test "a loss spike in Python: its finding breaks the training, its recording keeps it",
       %{tmp_dir: dir} do
    path = Path.join(dir, "spikes.tycho")
    script = Path.join(dir, "spikes.py")
    File.write!(script, @spikes)

    Tycho.Diagnosis.act(%{"loss_spike" => :break}, run: "pyspike", id: :python_spike_act)
    tail = Remote.tail(path, poll: 30, id: :python_spike_tail, from: :start)
    training = Task.async(fn -> python([script, Python.path(), path]) end)

    assert_receive {:event, %{"loss" => 9.0}, %{type: :spike, run: "pyspike"} = spike}, 10_000
    assert %{step: 30, epoch: 0, flight: %{index: 29}} = spike
    assert length(spike.window) == 29 and spike.median == 1.1

    assert_receive {:event, _, %{type: :findings, source: "flight", wait: true} = f}, 5000
    assert [%{id: "loss_spike", title: "Loss spike at step 30"}] = f.findings
    assert_receive {:event, _, %{type: :change, change: :break, run: "pyspike"}}, 5000

    Process.sleep(500)
    Control.request("pyspike", :resume)
    assert {:ok, {out, 0}} = Task.yield(training, 30_000)
    # Through a recording too, the training waits for the decision: it pauses right
    # after the step that jumped.
    assert String.trim(out) == "30"
    Remote.stop(tail)
    Tycho.stop(:python_spike_act)
    Control.reset("pyspike")

    assert [%{step: 30, loss: 9.0, flight: %{index: 29}} = read] = Tycho.Flight.spikes(path)
    assert Tycho.Flight.explain(read).text =~ "did not take this step apart"

    widget = Tycho.Kino.Flight.new(recording: path)
    assert %{live: false, spikes: [%{step: 30, explain: %{state: "none"}}]} = connect(widget)
  end

  test "the listener emits what Python sends, and forgets a run once done" do
    pid = Python.listen(id: :python_listen, path: false)

    send(
      pid,
      {:tycho, :erlang.term_to_binary({0, %{}, %{type: :start, run: "lst", epochs: 2}})}
    )

    assert_receive {:event, _, %{type: :start, run: "lst"}}, 1000

    # As the Python package writes it.
    {data, 0} =
      python([
        "-c",
        """
        import sys; sys.path.insert(0, sys.argv[1])
        from tycho.etf import encode, Atom as A
        sys.stdout.write(encode((5, {"loss": 0.5}, {A("type"): A("step"), A("run"): "lst", A("step"): 1, A("epoch"): 0})).hex())
        """,
        Python.path()
      ])

    send(pid, {:tycho, Base.decode16!(data, case: :lower)})
    assert_receive {:event, %{"loss" => 0.5}, %{type: :step, run: "lst", step: 1}}, 1000

    # Not an event, or an atom this node does not have: passed over.
    send(pid, {:tycho, "junk"})

    unknown =
      <<131, 104, 3, 97, 0, 116, 0, 0, 0, 0, 116, 0, 0, 0, 1, 119, 4, "type", 119, 9,
        "zz_unseen">>

    send(pid, {:tycho, unknown})
    send(pid, {:tycho, :erlang.term_to_binary({9, %{}, %{type: :done, run: "lst"}})})
    assert_receive {:event, _, %{type: :done, run: "lst"}}, 1000
    refute_received {:event, _, %{type: :zz_unseen}}

    assert Process.alive?(pid)
    Python.stop(:python_listen)
    refute Process.alive?(pid)
    assert_raise ArgumentError, ~r/unknown option/, fn -> Python.listen(colour: 1) end
    assert_raise ArgumentError, ~r/path: is true or false/, fn -> Python.listen(path: 3) end
    # Stopped twice: the second finds it gone.
    assert Python.stop(pid) == :ok
  end

  # `pythonx` is only there inside Livebook: this one prints what it is asked to send.
  @finder """
  import sys, types
  sys.path.insert(0, sys.argv[1])
  sent = types.ModuleType("pythonx")
  sent.send_tagged_object = lambda pid, tag, data: print(tag, data.hex())
  sys.modules["pythonx"] = sent
  import tycho

  class Loss:
      def __init__(self, value): self.value = value
      def detach(self): return self
      def __float__(self): return self.value
      def backward(self): pass

  class Model:
      training = True
      def state_dict(self): return {}
      def load_state_dict(self, given): pass
      def modules(self): return [self]

  class Optimizer(Model):
      param_groups = [{"lr": 0.01}]
      def zero_grad(self): pass
      def step(self): pass

  losses = [float(v) for v in sys.argv[2].split(",")]
  tycho.find_lr(Model(), Optimizer(), Loss, losses, steps=len(losses), pid=object(), name="rates")
  """

  test "a learning-rate test in Python says what one here would, and is drawn as it runs",
       %{tmp_dir: dir} do
    script = Path.join(dir, "finder.py")
    File.write!(script, @finder)
    :rand.seed(:exsss, {1, 2, 3})

    losses =
      for i <- 0..99 do
        at = -6 + 7 * i / 99

        1 - 0.8 / (1 + :math.exp(-3 * (at + 2))) + 5 * max(0, at) ** 2 +
          0.02 * :rand.normal()
      end

    {out, 0} = python([script, Python.path(), Enum.join(losses, ",")])

    widget = Tycho.Kino.LRFinder.new()
    page = connect(widget)
    assert page.points == []
    pid = Python.listen(id: :python_finder, path: false)

    for line <- String.split(out, "\n", trim: true) do
      ["tycho", data] = String.split(line, " ")
      send(pid, {:tycho, Base.decode16!(data, case: :lower)})
    end

    assert_receive {:event, _, %{type: :lr_range_done, run: "rates", result: result}}, 1000
    here = Tycho.LRFinder.suggest(result.points)
    assert_in_delta result.suggestion / here.suggestion, 1, 1.0e-9
    assert_in_delta result.steepest / here.steepest, 1, 1.0e-9
    assert {result.clear, result.lowest_at_end} == {here.clear, here.lowest_at_end}
    assert result.clear

    eventually(fn -> connect(widget)[:mark] end)
    page = connect(widget)
    assert page.mark.kind == "suggestion"
    assert length(page.points) == length(result.points)
    Python.stop(:python_finder)
  end
end
