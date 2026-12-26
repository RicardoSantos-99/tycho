defmodule Tycho.AxonTest do
  use ExUnit.Case, async: false

  setup do
    parent = self()
    Tycho.listen(:test_axon, fn m, meta -> send(parent, {:event, m, meta}) end)
    on_exit(fn -> Tycho.stop(:test_axon) end)
  end

  test "emits gradients and the run name at the end of each epoch" do
    x = Nx.tensor([[0.1, 0.2], [0.5, -0.3], [-0.4, 0.8], [0.9, 0.1]])
    y = Nx.tensor([[1.0], [0.0], [1.0], [0.0]])

    model =
      Axon.input("x", shape: {nil, 2})
      |> Axon.dense(3, activation: :relu)
      |> Axon.dense(1, activation: :sigmoid)

    model
    |> Axon.Loop.trainer(:binary_cross_entropy, :sgd, log: 0, seed: 0)
    |> Tycho.Axon.attach(
      every: 1,
      run: :test,
      hyperparams: [lr: 0.01],
      model: model,
      loss: :binary_cross_entropy,
      gradients: {x, y}
    )
    |> Axon.Loop.run([{x, y}], Axon.ModelState.empty(), epochs: 2)

    # The start carries the initial weights (where a landscape path begins).
    assert_received {:event, _, %{type: :start, run: :test, params: initial}}
    assert Nx.shape(initial["dense_0"]["kernel"]) == {2, 3}

    assert_received {:event, _, %{type: :step, hyperparams: %{lr: 0.01}}}
    assert_received {:event, _, %{type: :epoch, run: :test, gradients: g, params: p} = meta}

    assert meta.hyperparams == %{lr: 0.01}
    assert Map.keys(g) == Map.keys(p)
    assert Nx.shape(g["dense_0"]["kernel"]) == {2, 3}
  end

  describe "predictions:" do
    test "several numbers a row are refused in words" do
      model = Axon.input("x", shape: {nil, 2}) |> Axon.dense(3)
      x = Nx.iota({8, 2}, type: :f32)

      assert_raise ArgumentError, ~r/the targets have 3 columns .* several numbers a row/, fn ->
        fit(model, :mean_squared_error, {x, Nx.iota({8, 3}, type: :f32)}, [])
      end
    end

    defp fit(model, loss, {x, y}, opts, epochs \\ 2) do
      model
      |> Axon.Loop.trainer(loss, :adam, log: 0, seed: 0)
      |> Tycho.Axon.attach(
        Keyword.merge(
          [run: "p", model: model, loss: loss, validation: {x, y}, predictions: true],
          opts
        )
      )
      |> Axon.Loop.run([{x, y}], Axon.ModelState.empty(), epochs: epochs)
      |> Tycho.Axon.model_state()
    end

    defp sent do
      receive do
        {:event, _, %{type: :predictions} = meta} ->
          [Tycho.Predictions.from_event!(meta) | sent()]
      after
        0 -> []
      end
    end

    defp close?(a, b),
      do: a |> Nx.subtract(b) |> Nx.abs() |> Nx.reduce_max() |> Nx.to_number() < 1.0e-5

    test "sends the answers for the validation rows, before the epoch" do
      {x, _} = Nx.Random.normal(Nx.Random.key(1), shape: {60, 2})
      y = Nx.greater(x[[.., 0..0]], 0)
      # The model gives scores, and no sigmoid says it: its last layer does.
      model = Axon.input("x", shape: {nil, 2}) |> Axon.dense(1)
      loss = &Axon.Losses.binary_cross_entropy(&1, &2, from_logits: true, reduction: :mean)
      named = [inputs: true, features: ["a", "b"], classes: ["no", "yes"]]
      state = fit(model, loss, {x, y}, predictions: named)

      types = for {:event, _, meta} <- elem(Process.info(self(), :messages), 1), do: meta.type

      assert Enum.filter(types, &(&1 in [:predictions, :epoch])) ==
               ~w(predictions epoch predictions epoch)a

      assert_received {:event, %{"validation_accuracy" => first}, %{type: :epoch, epoch: 0}}
      assert_received {:event, %{"validation_accuracy" => _}, %{type: :epoch, epoch: 1}}

      assert [zero, last] = sent()
      assert zero.classes == ["no", "yes"] and zero.features == ["a", "b"]
      assert Nx.to_binary(zero.inputs) == Nx.to_binary(x)
      assert last.inputs == nil and last.epoch == 1 and last.index == Enum.to_list(0..59)
      p = model |> Axon.predict(state, x) |> Nx.sigmoid()
      assert close?(last.outputs[[.., 1..1]], p)

      right = Nx.equal(Nx.greater(zero.outputs[[.., 1]], 0.5), zero.y)
      assert_in_delta first, right |> Nx.mean() |> Nx.to_number(), 1.0e-6
    end

    test "of numbers, and of the pixels of a mask" do
      {x, _} = Nx.Random.normal(Nx.Random.key(1), shape: {60, 2})
      y = Nx.multiply(x[[.., 0]], 30)
      model = Axon.input("x", shape: {nil, 2}) |> Axon.dense(1) |> Axon.reshape({:batch})
      fit(model, :mean_squared_error, {x, y}, predictions: [samples: 20])
      assert [_, %{task: :regression, rows: 60} = last] = sent()
      assert length(last.index) == 20 and last.y == Nx.take(y, Nx.tensor(last.index))

      {x, _} = Nx.Random.normal(Nx.Random.key(1), shape: {4, 12, 12, 1})
      y = Nx.greater(x, 0.5) |> then(&Nx.concatenate([Nx.logical_not(&1), &1], axis: -1))

      model =
        Axon.input("x", shape: {nil, 12, 12, 1})
        |> Axon.conv(2, kernel_size: 1, activation: :softmax)

      state = fit(model, :categorical_cross_entropy, {x, y}, [])
      assert [_, last] = sent()
      assert length(last.index) == 576 and last.rows == 576
      told = model |> Axon.predict(state, x) |> Nx.reshape({576, 2})
      assert close?(last.outputs, told)
      found = Tycho.Predictions.measure(Nx.reshape(told, {4, 12, 12, 2}), y)
      assert_received {:event, %{"validation_iou" => iou} = m, %{type: :epoch, epoch: 1}}
      assert_in_delta iou, found.iou, 1.0e-6
      assert_in_delta m["validation_accuracy"], found.accuracy, 1.0e-6
    end

    test "of several labels a row, with the scores of all of them" do
      {x, _} = Nx.Random.normal(Nx.Random.key(1), shape: {300, 2})
      y = Nx.stack([Nx.greater(x[[.., 0]], 0), Nx.greater(x[[.., 1]], 1), x[[.., 0]]], axis: 1)
      y = Nx.greater(y, 0.5)
      scores = Axon.input("x", shape: {nil, 2}) |> Axon.dense(3)
      logits = &Axon.Losses.binary_cross_entropy(&1, &2, from_logits: true, reduction: :mean)
      # A last layer of sigmoids, and one that only the loss makes so.
      for {model, loss} <- [
            {Axon.sigmoid(scores), :binary_cross_entropy},
            {scores, logits}
          ] do
        opts = [predictions: [samples: 50, classes: ~w(a b c)]]
        state = fit(model, loss, {x, y}, opts)

        assert_received {:event, %{"validation_f1" => f1} = m, %{type: :epoch, epoch: 1} = meta}
        refute is_map_key(m, "validation_accuracy") or is_map_key(meta, :baseline)

        assert [%{classes: ~w(a b c)}, last] = sent()
        assert last.task == :labels and last.rows == 300 and length(last.index) == 50
        assert last.y == y |> Nx.take(Nx.tensor(last.index)) |> Nx.as_type(:u8)

        p = Axon.predict(model, state, x)
        p = if model == scores, do: Nx.sigmoid(p), else: p
        assert close?(last.outputs, Nx.take(p, Nx.tensor(last.index)))
        seen = Tycho.Labels.measure(p, y)
        assert_in_delta f1, seen.f1, 1.0e-6
        assert_in_delta m["validation_average_precision"], seen.average_precision, 1.0e-6
      end

      # One label in every row, when it is said.
      y = Nx.equal(Nx.new_axis(Nx.argmax(x, axis: 1), 1), Nx.tensor([0, 1, 2]))
      fit(Axon.sigmoid(scores), :binary_cross_entropy, {x, y}, predictions: [task: :labels])
      assert [%{task: :labels}, _] = sent()
    end

    test "of a model that copies its input, with how well the anomalies come first" do
      {x, _} = Nx.Random.normal(Nx.Random.key(1), shape: {3000, 4})
      odd = for i <- 0..2999, do: if(rem(i, 30) == 0, do: 1, else: 0)
      x = Nx.multiply(x, Nx.add(1, Nx.new_axis(Nx.tensor(odd), 1)))
      model = Axon.input("x", shape: {nil, 4}) |> Axon.dense(2) |> Axon.dense(4)
      loss = :mean_squared_error

      state =
        fit(model, loss, {x, x},
          predictions: [samples: 700, anomalies: odd, features: ~w(a b c d)]
        )

      assert_received {:event, m, %{type: :epoch, epoch: 1} = meta}
      refute is_map_key(m, "validation_accuracy") or is_map_key(meta, :baseline)

      assert [_, last] = sent()
      assert last.task == :copies and last.rows == 3000 and length(last.index) == 700
      assert last.features == ~w(a b c d)
      copies = Axon.predict(model, state, x)
      some = &Nx.take(&1, Nx.tensor(last.index))
      errors = Tycho.Anomaly.errors(some.(copies), some.(x))
      assert close?(last.outputs, Nx.new_axis(errors, 1))
      # Of all the rows, not of those that are sent.
      whole = Tycho.Anomaly.measure(copies, x, anomalies: odd)
      assert_in_delta m["validation_auc"], whole.auc, 1.0e-6
      assert_in_delta m["validation_average_precision"], whole.average_precision, 1.0e-6

      mixed = Tycho.Anomaly.shuffle(some.(x))
      theirs = Axon.predict(model, state, mixed)
      asked = [anomalies: some.(Nx.tensor(odd)), shuffled: theirs]
      seen = Tycho.Anomaly.measure(some.(copies), some.(x), asked)
      assert_in_delta last.copies.shuffled.auc, seen.shuffled.auc, 1.0e-3

      # Rare ones are looked for, and nothing has to be known of them.
      fit(model, loss, {x, x}, predictions: [anomalies: odd])
      assert [_, %{index: index}] = sent()
      assert length(index) == 3000
      flush()
      fit(model, loss, {x, x}, predictions: true)
      assert [_, %{task: :copies, y: nil, index: index}] = sent()
      assert length(index) == 2000
      assert_received {:event, m, %{type: :epoch, epoch: 1}}
      refute is_map_key(m, "validation_auc")

      # Images, and the rows without the noise that the model is given: said, not guessed.
      images = Nx.reshape(x, {3000, 2, 2, 1})

      cleaner =
        Axon.input("x", shape: {nil, 2, 2, 1})
        |> Axon.flatten()
        |> Axon.dense(4)
        |> Axon.reshape({:batch, 2, 2, 1})

      fit(cleaner, loss, {images, images}, predictions: [samples: 30])
      assert [_, %{copies: %{shape: {30, 2, 2, 1}, shuffled: nil}}] = sent()
      noisy = Nx.add(x, 0.1)
      fit(model, loss, {noisy, x}, predictions: [task: :copies, samples: 30])
      assert [_, %{task: :copies, copies: %{shuffled: nil}}] = sent()

      for {message, y, opts} <- [
            {~r/anomalies: are of a model that copies/, x[[.., 0..0]],
             [anomalies: odd, task: :regression]},
            {~r/classes: is not of a model that copies/, x, [classes: ["a"]]},
            {~r/anomalies:/, x, [anomalies: [1, 0]]}
          ],
          do:
            assert_raise(ArgumentError, message, fn ->
              fit(model, loss, {x, y}, predictions: opts)
            end)
    end

    defp recommender do
      [user, film] = for n <- ["user", "film"], do: Axon.input(n, shape: {nil})
      add = [Axon.embedding(user, 5, 1), Axon.embedding(film, 4, 1)]
      both = Nx.tensor(for u <- 0..4, f <- 0..3, do: [u, f])
      ratings = Nx.tensor(for(u <- 0..4, f <- 0..3, do: [rem(u + f, 5) + 1.0]))
      {Axon.add(add), %{"user" => both[[.., 0]], "film" => both[[.., 1]]}, both, ratings}
    end

    test "of a model with several inputs, whose answers are numbers" do
      {model, x, both, y} = recommender()
      named = [inputs: both, features: ["user", "film"]]
      state = fit(model, :mean_squared_error, {x, y}, predictions: named)
      assert [%{task: :regression} = zero, %{task: :regression} = last] = sent()
      assert zero.inputs == both and zero.features == ["user", "film"]
      assert close?(last.outputs, Axon.predict(model, state, x))

      for {inputs, message} <- [
            {true, ~r/Of several, give the rows to send, the inputs side by side/},
            {both[0..3], ~r/inputs: has 4 rows but y has 20/},
            {:all, ~r/inputs: is true or a tensor with the rows to send, got: :all/}
          ],
          do:
            assert_raise(ArgumentError, message, fn ->
              fit(model, :mean_squared_error, {x, y}, predictions: [inputs: inputs])
            end)
    end

    test "what it cannot send is refused before the training" do
      x = Nx.iota({4, 2}, type: :f32)
      model = Axon.input("x", shape: {nil, 2}) |> Axon.dense(3, activation: :softmax)

      for {message, y, opts} <- [
            {~r/a label is 7/, Nx.tensor([0, 1, 7, 2]), []},
            {~r/neither one-hot nor labels/s,
             Nx.tensor([[1, 2, 0], [1, 0, 1], [0, 0, 0], [0, 1, 0]]), []},
            {~r/4 labels a row, and the model gives 3/, Nx.greater(Nx.eye(4), 1), []},
            {~r/labels: has 2 names, and y 3|2 names/s,
             Nx.tensor([[1, 1, 0], [1, 0, 1], [0, 0, 0], [0, 1, 0]]),
             predictions: [classes: ["a", "b"]]},
            {~r/samples: is how many/, Nx.tensor([0, 1, 1, 2]), predictions: [samples: 0]},
            {~r/unknown option/, Nx.tensor([0, 1, 1, 2]), predictions: [sample: 9]},
            {~r/sent with inputs: true/, Nx.tensor([0, 1, 1, 2]),
             predictions: [features: ["a", "b"]]}
          ],
          do:
            assert_raise(ArgumentError, message, fn ->
              fit(model, :categorical_cross_entropy, {x, y}, opts)
            end)

      # A language model, whose classes are the words.
      model = Axon.input("x", shape: {nil, 4}) |> Axon.embedding(1200, 2) |> Axon.dense(1200)
      words = Nx.broadcast(0, {3, 4})

      assert_raise ArgumentError, ~r/1200 classes, and up to 1000/, fn ->
        fit(model, :categorical_cross_entropy, {words, words}, [])
      end

      assert_raise ArgumentError, ~r/predictions: are of the rows of validation:/, fn ->
        model
        |> Axon.Loop.trainer(:mean_squared_error, :sgd)
        |> Tycho.Axon.attach(predictions: true)
      end
    end
  end

  test "model_state/1 gives the weights of a trained loop, on Axon 0.8 and 0.9" do
    x = Nx.tensor([[0.1, 0.2], [0.5, -0.3], [-0.4, 0.8], [0.9, 0.1]])
    y = Nx.tensor([[1.0], [0.0], [1.0], [0.0]])
    model = Axon.input("x", shape: {nil, 2}) |> Axon.dense(1, activation: :sigmoid)
    loop = Axon.Loop.trainer(model, :binary_cross_entropy, :sgd, log: 0, seed: 0)

    trained = Axon.Loop.run(loop, [{x, y}], Axon.ModelState.empty(), epochs: 2)
    state = Tycho.Axon.model_state(trained)
    assert %Axon.ModelState{} = state
    assert Nx.shape(Axon.predict(model, state, x)) == {4, 1}

    # Halted by another handler, and given what it already returned.
    halted =
      loop
      |> Axon.Loop.handle_event(:epoch_completed, &{:halt_loop, &1})
      |> Axon.Loop.run([{x, y}], Axon.ModelState.empty(), epochs: 5)

    assert %Axon.ModelState{} = Tycho.Axon.model_state(halted)
    assert Tycho.Axon.model_state(state) == state

    # A loop of its own, with no weights in its state.
    assert_raise ArgumentError, ~r/no weights in its state/, fn ->
      Tycho.Axon.model_state(%Axon.Loop.State{step_state: %{i: 3}})
    end

    assert_raise ArgumentError, ~r/what Axon.Loop.run\/4 returns/, fn ->
      Tycho.Axon.model_state(%{"dense_0" => %{}})
    end
  end

  test "validation adds validation_loss and the training metrics to epoch events" do
    x = Nx.tensor([[0.1, 0.2], [0.5, -0.3], [-0.4, 0.8], [0.9, 0.1]])
    y = Nx.tensor([[1.0], [0.0], [1.0], [0.0]])

    model =
      Axon.input("x", shape: {nil, 2})
      |> Axon.dense(4, activation: :tanh)
      |> Axon.dense(1, activation: :sigmoid)

    model
    |> Axon.Loop.trainer(:binary_cross_entropy, :adam, log: 0, seed: 0)
    |> Axon.Loop.metric(:accuracy)
    |> Tycho.Axon.attach(
      every: 1,
      params: false,
      model: model,
      loss: :binary_cross_entropy,
      validation: [{x[0..1], y[0..1]}, {x[2..3], y[2..3]}]
    )
    |> Axon.Loop.early_stop("validation_loss", patience: 50)
    |> Axon.Loop.run([{x, y}], Axon.ModelState.empty(), epochs: 3)

    assert_received {:event, m, %{type: :epoch, epoch: 0, step: _} = meta}
    refute Map.has_key?(meta, :params)
    assert is_float(m["validation_loss"]) and m["validation_loss"] > 0
    assert m["validation_accuracy"] in [0.0, 0.25, 0.5, 0.75, 1.0]
    assert Map.has_key?(m, "loss")
  end

  test "of several labels a row, the accuracy of one class per row is not measured" do
    {x, _} = Nx.Random.normal(Nx.Random.key(1), shape: {20, 3})
    y = Nx.greater(x, 0)
    model = Axon.input("x", shape: {nil, 3}) |> Axon.dense(3, activation: :sigmoid)

    run = fn opts ->
      model
      |> Axon.Loop.trainer(:binary_cross_entropy, :adam, log: 0, seed: 0)
      |> Axon.Loop.metric(:accuracy)
      |> Axon.Loop.metric(:precision)
      |> Tycho.Axon.attach(
        [model: model, loss: :binary_cross_entropy, validation: {x, y}, params: false] ++ opts
      )
      |> Axon.Loop.run([{x, y}], Axon.ModelState.empty(), epochs: 2)
    end

    said = ExUnit.CaptureLog.capture_log(fn -> run.([]) end)
    assert said =~ "no validation accuracy is measured" and said =~ "the first of the row's"
    assert length(String.split(said, "no validation accuracy")) == 2

    for epoch <- 0..1 do
      assert_received {:event, m, %{type: :epoch, epoch: ^epoch}}
      assert is_map_key(m, "validation_precision") and is_map_key(m, "validation_loss")
      refute is_map_key(m, "validation_accuracy")
    end

    for asked <- [[:accuracy], [accuracy: []]] do
      assert_raise ArgumentError, ~r/attach\/2: metrics: .*one class per row/, fn ->
        run.(metrics: asked)
      end
    end

    right = fn y, p -> Nx.mean(Nx.equal(Nx.greater(p, 0.5), y)) end
    assert ExUnit.CaptureLog.capture_log(fn -> run.(metrics: [accuracy: right]) end) == ""
    assert_received {:event, %{"validation_accuracy" => a}, %{type: :epoch, epoch: 0}}
    assert a >= 0 and a <= 1
  end

  test "the validation loss by parts of its rows" do
    n = 64
    x = Nx.iota({n, 2}) |> Nx.divide(n)
    y = Nx.iota({n, 1}) |> Nx.remainder(2) |> Nx.as_type(:f32)
    model = Axon.input("x", shape: {nil, 2}) |> Axon.dense(1)

    run = fn validation, loss ->
      model
      |> Axon.Loop.trainer(:mean_squared_error, :sgd, log: 0, seed: 0)
      |> Tycho.Axon.attach(model: model, loss: loss, validation: validation)
      |> Axon.Loop.run([{x, y}], Axon.ModelState.empty(), epochs: 1)

      assert_received {:event, m, %{type: :epoch, epoch: 0} = meta}
      {m["validation_loss"], meta}
    end

    {_, %{validation_parts: parts, params: params}} = run.({x, y}, :mean_squared_error)
    off = Nx.subtract(Axon.predict(model, params, x), y) |> Nx.pow(2) |> Nx.to_flat_list()
    # The first, the eleventh, the twenty-first... of the rows, six in each.
    for {part, i} <- Enum.with_index(parts) do
      rows = for k <- 0..5, do: Enum.at(off, i + 10 * k)
      assert_in_delta part, Enum.sum(rows) / 6, 1.0e-5
    end

    assert length(parts) == 10

    # Too few rows to tell, and a loss that does not come out as a number for some of them.
    {_, meta} = run.({x[0..48], y[0..48]}, :mean_squared_error)
    refute is_map_key(meta, :validation_parts)

    whole = fn y, p ->
      if Nx.axis_size(y, 0) < n,
        do: raise("the rows go together"),
        else: Nx.mean(Nx.subtract(y, p))
    end

    {loss, meta} = run.({x, y}, whole)
    assert is_float(loss)
    refute is_map_key(meta, :validation_parts)
  end

  test "custom validation metrics and missing options" do
    assert [{"acc", _}, {"precision", _}] =
             Tycho.Axon.metric_fns([{"acc", fn _, _ -> 1 end}, {:precision, []}], %{})

    assert [{"accuracy", _}] = Tycho.Axon.metric_fns(:auto, %{"loss" => 0, "accuracy" => 1})

    assert_raise ArgumentError, ~r/:model/, fn ->
      Tycho.Axon.attach(Axon.Loop.loop(fn _, s -> s end),
        validation: {Nx.iota({2, 1}), Nx.iota({2})}
      )
    end

    assert_raise ArgumentError, ~r/no :nope/, fn ->
      Tycho.Axon.metric_fns([:nope], %{})
    end
  end

  test "a filtered listener ignores other runs" do
    parent = self()
    Tycho.listen(:test_filter, fn _, meta -> send(parent, {:filtered, meta.run}) end, run: :a)

    Tycho.emit(%{}, %{type: :step, run: :b})
    Tycho.emit(%{}, %{type: :step, run: :a})
    assert_received {:filtered, :a}
    refute_received {:filtered, :b}
    Tycho.stop(:test_filter)
  end

  test "reports the mean loss of each interval, not Axon's mean since the start" do
    key = make_ref()
    state = fn i, loss -> %{step_state: %{i: Nx.tensor(i), loss: Nx.tensor(loss)}} end

    # 5 batches averaging 0.6, then 5 more averaging 0.4: Axon says 0.5 at the end
    assert {%{"loss" => a}, nil} = Tycho.Axon.interval_loss(%{"loss" => 0.6}, state.(5, 0.6), key)
    assert_in_delta a, 0.6, 1.0e-6

    assert {%{"loss" => b}, nil} =
             Tycho.Axon.interval_loss(%{"loss" => 0.5}, state.(10, 0.5), key)

    assert_in_delta b, 0.4, 1.0e-6

    # without the trainer's step state, the metrics pass through
    assert Tycho.Axon.interval_loss(%{"x" => 1}, %{step_state: %{}}, key) == {%{"x" => 1}, nil}

    # A training that diverged: its NaN loss passes through, the training goes on.
    nan = %{"loss" => :nan}
    assert Tycho.Axon.interval_loss(nan, state.(15, :nan), key) == {nan, nil}
    # At the first one Axon's own metric is still that of the step before.
    was = %{"loss" => 0.5, "accuracy" => 0.7}
    key = make_ref()
    {_, nil} = Tycho.Axon.interval_loss(was, state.(10, 0.5), key)

    assert Tycho.Axon.interval_loss(was, state.(15, :nan), key) ==
             {%{"loss" => :nan, "accuracy" => 0.7}, nil}

    # Nothing was trained since: there is no loss, and no metric.
    assert Tycho.Axon.interval_loss(%{"loss" => 0.0}, state.(15, :nan), key) == {%{}, nil}

    assert {%{"loss" => 0.3}, nil} =
             Tycho.Axon.interval_loss(%{"loss" => 0.3}, state.(20, 0.3), key)
  end

  test "a loss that is only rounding is not reported" do
    key = make_ref()
    state = fn i, loss -> %{step_state: %{i: Nx.tensor(i), loss: Nx.tensor(loss)}} end
    # Ten steps of 10¹⁰, then ten of about 40: the f32 of the running mean cannot hold them.
    assert {%{"loss" => 1.0e10}, nil} =
             Tycho.Axon.interval_loss(%{"loss" => 1.0e10}, state.(10, 1.0e10), key, 1000)

    # What is known is that it is below a limit.
    assert {%{"acc" => 0.5} = metrics, limit} =
             Tycho.Axon.interval_loss(
               %{"loss" => 5.0e9, "acc" => 0.5},
               state.(20, 5.0e9),
               key,
               1000
             )

    refute is_map_key(metrics, "loss")
    assert limit > 40 and limit < 1.0e5

    # A million steps of 0.3 are fine.
    key = make_ref()
    Tycho.Axon.interval_loss(%{"loss" => 0.3}, state.(1_000_000, 0.3), key)

    assert {%{"loss" => _}, nil} =
             Tycho.Axon.interval_loss(%{"loss" => 0.3}, state.(1_000_010, 0.3), key)
  end

  test "a loss too small for the rounding of a few steps is that of more of them" do
    mean = fn i, total -> Nx.tensor(total / i, type: :f32) end
    state = fn i, total -> %{step_state: %{i: Nx.tensor(i), loss: mean.(i, total)}} end
    key = make_ref()
    # After a loss of 10⁶, steps of 0.3, read ten at a time: right, or not there.
    {_, nil} = Tycho.Axon.interval_loss(%{}, state.(10, 1.0e6), key, 1000)

    read =
      for n <- 1..100 do
        i = 10 + 10 * n
        {metrics, limit} = Tycho.Axon.interval_loss(%{}, state.(i, 1.0e6 + 3.0 * n), key, 1000)
        {metrics["loss"], limit}
      end

    losses = for {loss, _} <- read, loss, do: loss
    assert length(losses) in 5..99
    for loss <- losses, do: assert_in_delta(loss, 0.3, 0.06)

    # Until the first of them, that it is no longer the 10⁵ of the first reading.
    {before, later} = Enum.split_while(read, fn {loss, _} -> loss == nil end)
    assert [_ | _] = before
    for {_, limit} <- before, do: assert(limit > 0.3 and limit < 100)
    for {_, limit} <- later, do: assert(limit == nil)

    # An epoch does not wait: its loss is of its own steps.
    key = make_ref()
    {_, nil} = Tycho.Axon.interval_loss(%{}, state.(10, 1.0e6), key)
    assert {%{}, limit} = Tycho.Axon.interval_loss(%{}, state.(20, 1.0e6 + 0.3), key)
    assert limit > 0.03
  end

  test "the loss of the first batch, and the layers that are frozen" do
    {x, key} = Nx.Random.normal(Nx.Random.key(1), shape: {16, 2})
    {y, _} = Nx.Random.normal(key, shape: {16, 1})

    model =
      Axon.input("x", shape: {nil, 2})
      |> Axon.dense(3, activation: :tanh)
      |> freeze()
      |> Axon.dense(1)

    run = fn rows ->
      data = Stream.zip(Nx.to_batched(x, rows), Nx.to_batched(y, rows))

      model
      |> Axon.Loop.trainer(:mean_squared_error, :sgd, log: 0, seed: 0)
      |> Tycho.Axon.attach(every: 2, run: :first)
      |> Axon.Loop.run(data, Axon.ModelState.empty(), epochs: 1)

      assert_received {:event, _, %{type: :start, params: initial}}
      assert_received {:event, _, %{type: :step} = step}
      assert_received {:event, _, %{type: :epoch} = epoch}
      {initial, step, epoch}
    end

    {initial, step, epoch} = run.(8)
    {_, predict} = Axon.build(model)
    said = predict.(Axon.ModelState.new(initial), x[0..7])
    first = said |> Nx.subtract(y[0..7]) |> Nx.pow(2) |> Nx.mean() |> Nx.to_number()
    assert_in_delta step.first_loss, first, 1.0e-4
    assert epoch.frozen == ["dense_0"]

    assert Nx.to_number(
             Nx.all_close(epoch.params["dense_0"]["kernel"], initial["dense_0"]["kernel"])
           ) == 1

    # Of a batch of two, the loss is too much of a chance.
    {_, step, _} = run.(2)
    refute Map.has_key?(step, :first_loss)
  end

  # Deprecated for Axon.ModelState.freeze/2, which the loop does not heed.
  defp freeze(model), do: apply(Axon, :freeze, [model])

  test "how often always saying the most common class is right goes with the epochs" do
    b = &Tycho.Baseline.of/1
    assert b.(Nx.tensor([[0], [0], [0], [1]])) == %{rows: 4, accuracy: 0.75}
    assert b.(Nx.tensor([2, 0, 2, 1, 2])) == %{rows: 5, accuracy: 0.6}
    assert b.(Nx.tensor([[0, 1], [0, 1], [1, 0], [0, 1]])) == %{rows: 4, accuracy: 0.75}
    # A number to predict, or several.
    assert b.(Nx.tensor([[0.5], [1.5]])) == nil
    assert b.(Nx.tensor([[1, 1], [0, 1]])) == nil

    # The next word at each place of a text, by its index: only the shape of the answers tells.
    words = Nx.tensor([[3, 1, 3], [0, 3, 2]])
    each = %{rows: 6, accuracy: 0.5, positions: true}
    assert Tycho.Baseline.of(words, {2, 3, 4}) == each
    assert Tycho.Baseline.of(Nx.new_axis(words, -1), {2, 3, 4}) == each
    assert Tycho.Baseline.of(words, {2, 3}) == b.(words)
    # A row of numbers for each position is no index.
    assert Tycho.Baseline.of(Nx.tensor([[0.5, 1.5]]), {1, 2, 4}) == nil
  end

  # Axon up to 0.9 forgets sparse: true when the model ends in a softmax: the loss it lowers is
  # not the one it was given.
  test "a loss that is another one in the step of the training" do
    {x, _} = Nx.Random.normal(Nx.Random.key(0), shape: {40, 5, 3})
    index = Nx.argmax(x, axis: -1)
    hot = Nx.equal(Nx.new_axis(index, -1), Nx.iota({1, 1, 3})) |> Nx.as_type(:f32)
    logits = Axon.input("x", shape: {nil, 5, 3}) |> Axon.dense(3)
    softmax = Axon.softmax(logits)
    cross = &Axon.Losses.categorical_cross_entropy/3
    sparse = &cross.(Nx.new_axis(&1, -1), &2, [reduction: :mean] ++ &3)

    run = fn model, loss, y ->
      batches = [{x[0..19], y[0..19]}, {x[20..39], y[20..39]}]

      log =
        ExUnit.CaptureLog.capture_log(fn ->
          model
          |> Axon.Loop.trainer(loss, :sgd, log: 0, seed: 0)
          |> Tycho.Axon.attach(model: model, loss: loss, validation: {x, y}, metrics: [])
          |> Axon.Loop.run(batches, Axon.ModelState.empty(), epochs: 1)
        end)

      {log, List.last(for {:event, _, %{type: :epoch} = meta} <- flush(), do: meta)}
    end

    # What this Axon does, asked of it.
    z = Nx.tensor([[1.0, 2.0, 0.5]])
    ask = &cross.(Nx.tensor([[2]]), Axon.Activations.softmax(&1), sparse: true)
    wrong? = Nx.to_number(Nx.subtract(Nx.Defn.jit(ask).(z), ask.(z))[0]) |> abs() > 0.01

    {log, meta} = run.(softmax, &sparse.(&1, &2, sparse: true), index)

    if wrong? do
      assert %{inside: inside, outside: outside} = meta.other_loss
      assert inside > outside + 0.5
      assert log =~ "The training lowers another loss than the one it was given"
    else
      refute Map.has_key?(meta, :other_loss)
    end

    # Each index with the baseline of its place, and nothing to say of what is right.
    assert %{positions: true, rows: 200} = meta.baseline

    for {model, loss, y} <- [
          {logits, &sparse.(&1, &2, sparse: true, from_logits: true), index},
          {softmax, &cross.(&1, &2, reduction: :mean), hot},
          # Axon warns of this one, and the training is right: it uses the logits.
          {softmax, &sparse.(&1, &2, sparse: true, from_logits: true), index}
        ] do
      {log, meta} = run.(model, loss, y)
      refute Map.has_key?(meta, :other_loss)
      refute log =~ "another loss"
    end
  end

  test "a softmax over a single output is said, and a sigmoid is not" do
    x = Nx.iota({64, 1}, type: :f32) |> Nx.divide(64)
    y = Nx.greater(x, 0.5)

    run = fn activation ->
      Axon.input("x", shape: {nil, 1})
      |> Axon.dense(1, activation: activation)
      |> Axon.Loop.trainer(:binary_cross_entropy, :sgd, log: 0, seed: 0)
      |> Tycho.Axon.attach([])
      |> Axon.Loop.run([{x, y}], Axon.ModelState.empty(), epochs: 2)

      List.last(for {:event, _, %{type: :epoch} = meta} <- flush(), do: meta)
    end

    meta = run.(:softmax)
    assert meta.always_one

    assert [%{id: "always_one", level: "critical"} = a] =
             Tycho.Health.new() |> Tycho.Health.observe(%{}, meta) |> Tycho.Health.alerts()

    assert a.hint =~ "end the model in a sigmoid"
    refute Map.has_key?(run.(:sigmoid), :always_one)
  end

  test "a model with several inputs: validation and gradients" do
    a = Axon.input("a", shape: {nil, 1})
    b = Axon.input("b", shape: {nil, 1})
    model = Axon.concatenate([a, b]) |> Axon.dense(1)
    x = Nx.iota({2000, 1}, type: :f32) |> Nx.divide(2000)
    data = {%{"a" => x, "b" => Nx.multiply(x, 2)}, Nx.multiply(x, 3)}
    me = self()
    Tycho.listen(:multi_test, fn m, meta -> if meta.type == :epoch, do: send(me, {m, meta}) end)

    run = fn validation ->
      model
      |> Axon.Loop.trainer(:mean_squared_error, :sgd, log: 0)
      |> Tycho.Axon.attach(
        model: model,
        loss: :mean_squared_error,
        gradients: data,
        validation: validation
      )
      |> Axon.Loop.run([data], Axon.ModelState.empty(), epochs: 1)

      assert_receive {m, meta}, 2000
      assert meta.gradients["dense_0"]["kernel"].shape == {2, 1}
      m["validation_loss"]
    end

    assert is_float(run.(data))
    assert is_float(run.([data, data]))
    assert_raise ArgumentError, ~r/validation: takes/, fn -> run.({x, x, x}) end
    Tycho.stop(:multi_test)
  end

  test "recurrent layers whose gradient this Nx gets wrong" do
    net = fn opts ->
      {o, _} = Axon.input("x", shape: {nil, 6, 2}) |> Axon.gru(3, opts)
      o |> Axon.nx(& &1[[.., -1, ..]]) |> Axon.dense(1)
    end

    # What it says is what finite differences say.
    {init, predict} = Axon.build(net.([]), seed: 0)
    {x, _} = Nx.Random.normal(Nx.Random.key(0), shape: {1, 6, 2})
    s = init.(x, Axon.ModelState.empty())
    f = fn x -> predict.(s, x) |> Nx.sum() end
    grad = Nx.Defn.grad(x, f)[[0, 4, 0]] |> Nx.to_number()
    step = Nx.put_slice(Nx.broadcast(0.0, {1, 6, 2}), [0, 4, 0], Nx.tensor([[[1.0e-2]]]))
    up = f.(Nx.add(x, step)) |> Nx.to_number()
    down = f.(Nx.subtract(x, step)) |> Nx.to_number()
    wrong? = abs(grad - (up - down) / 2.0e-2) > 1.0e-3

    if wrong? do
      assert %{layers: ["gru_0"], nx: nx} = Tycho.Axon.last_step_only(net.([]))
      assert nx == to_string(Application.spec(:nx, :vsn))
    else
      assert Tycho.Axon.last_step_only(net.([])) == nil
    end

    assert Tycho.Axon.last_step_only(net.(unroll: :static)) == nil
    assert Tycho.Axon.last_step_only(Axon.input("x", shape: {nil, 2}) |> Axon.dense(1)) == nil
  end

  defp tiny do
    x = Nx.tensor([[0.1, 0.2], [0.5, -0.3], [-0.4, 0.8], [0.9, 0.1], [0.3, 0.3], [-0.2, 0.6]])
    y = Nx.tensor([[1.0], [0.0], [1.0], [0.0], [1.0], [0.0]])

    model =
      Axon.input("x", shape: {nil, 2})
      |> Axon.dense(3, activation: :relu)
      |> Axon.dense(1, activation: :sigmoid)

    data = Enum.zip(Nx.to_batched(x, 2) |> Enum.to_list(), Nx.to_batched(y, 2) |> Enum.to_list())
    trainer = fn -> Axon.Loop.trainer(model, :binary_cross_entropy, :sgd, log: 0, seed: 0) end
    %{x: x, y: y, model: model, data: data, trainer: trainer}
  end

  defp epoch_steps do
    for {:event, _, %{type: :epoch, step: step}} <- flush(), do: step
  end

  defp flush do
    receive do
      message -> [message | flush()]
    after
      0 -> []
    end
  end

  test "an epoch event carries the step it ends on, whatever every: is" do
    %{data: data, trainer: trainer} = tiny()

    trainer.()
    |> Tycho.Axon.attach(run: "late", every: 100, params: false)
    |> Axon.Loop.run(data, Axon.ModelState.empty(), epochs: 2)

    assert epoch_steps() == [3, 6]
  end

  test "a training that goes on with Axon's from_state counts on from its steps" do
    %{data: data, trainer: trainer} = tiny()

    state =
      trainer.()
      |> Tycho.Axon.attach(run: "first", every: 1, params: false)
      |> Axon.Loop.run(data, Axon.ModelState.empty(), epochs: 2)

    flush()

    # Axon 0.8 returns the model state: from_state needs the loop's (0.9).
    if is_struct(state, Axon.Loop.State) do
      trainer.()
      |> Tycho.Axon.attach(run: "on", every: 1, params: false)
      |> Axon.Loop.from_state(state)
      |> Axon.Loop.run(data, %{}, epochs: 2)

      assert epoch_steps() == [9, 12]
    end
  end

  test "options are checked when attached, not in the first epoch" do
    %{x: x, y: y, model: model, trainer: trainer} = tiny()
    with_model = [model: model, loss: :binary_cross_entropy]

    for {opts, message} <- [
          {[every: 0], ~r/every: is a positive integer/},
          {[every: nil], ~r/every: is a positive integer/},
          {[params: "no"], ~r/params: is true or false/},
          {[hyperparams: "lr=1"], ~r/hyperparams: is a map/},
          {[model: model, loss: :nope, validation: {x, y}], ~r/loss: is the name/},
          {[model: "net", loss: :binary_cross_entropy, validation: {x, y}],
           ~r/model: is an Axon/},
          {[metrics: [:accuracy]], ~r/metrics: are computed on validation/},
          {with_model ++ [validation: {x, y}, metrics: :none], ~r/metrics: is :auto/},
          {with_model ++ [validation: {x, y}, metrics: [:nope]], ~r/no :nope/},
          {with_model ++ [validation: x], ~r/validation: is \{x, y\}/},
          {with_model ++ [validation: []], ~r/empty list/},
          {with_model ++ [validation: {x, y[0..2]}], ~r/x has 6 rows but y has 3/},
          {with_model ++ [gradients: {x, y[0..2]}], ~r/x has 6 rows but y has 3/}
        ] do
      assert_raise ArgumentError, message, fn -> Tycho.Axon.attach(trainer.(), opts) end
    end

    assert_raise ArgumentError, ~r/already, and every event would go out twice/, fn ->
      trainer.() |> Tycho.Axon.attach() |> Tycho.Axon.attach()
    end
  end

  test "validation rows the model cannot take fail as the training starts" do
    %{x: x, y: y, model: model, data: data, trainer: trainer} = tiny()

    for {xv, yv} <- [{Nx.concatenate([x, x], axis: 1), y}, {x, Nx.reshape(y, {6})}] do
      loop =
        Tycho.Axon.attach(trainer.(),
          run: "shape",
          model: model,
          loss: :binary_cross_entropy,
          validation: {xv, yv}
        )

      assert_raise ArgumentError, ~r/validation: the model cannot be evaluated on it/, fn ->
        Axon.Loop.run(loop, data, Axon.ModelState.empty(), epochs: 1)
      end

      assert epoch_steps() == []
    end
  end

  test "the first loss that is NaN is said at once" do
    %{data: data, trainer: trainer, x: x, y: y} = tiny()
    {:ok, at} = Agent.start_link(fn -> 0 end)
    bad = {Nx.multiply(x[0..1], Nx.Constants.nan()), y[0..1]}

    # (Axon takes one batch more, to build the state.)
    data =
      Stream.repeatedly(fn ->
        if Agent.get_and_update(at, &{&1, &1 + 1}) == 5, do: bad, else: hd(data)
      end)

    trainer.()
    |> Tycho.Axon.attach(run: "nan", every: 1)
    |> Axon.Loop.run(data, Axon.ModelState.empty(), epochs: 1, iterations: 8)

    losses = for {:event, m, %{type: :step} = meta} <- received(), do: {meta.step, m["loss"]}
    assert [{2, a}, {3, b}, {4, c} | after_it] = losses
    assert Enum.all?([a, b, c], &is_number/1)
    assert after_it == for(step <- 5..8, do: {step, :nan})
  end

  test "an epoch that got no batches has no metrics, and the log says it once" do
    import ExUnit.CaptureLog
    %{data: data, trainer: trainer} = tiny()
    {:ok, reads} = Agent.start_link(fn -> 0 end)

    # Read once to build the state and once to train.
    data =
      Stream.resource(
        fn -> Agent.get_and_update(reads, &{&1, &1 + 1}) end,
        fn read -> if read in [0, 1], do: {data, :end}, else: {:halt, nil} end,
        fn _ -> :ok end
      )

    log =
      capture_log(fn ->
        trainer.()
        |> Tycho.Axon.attach(run: "once", every: 1)
        |> Axon.Loop.run(data, Axon.ModelState.empty(), epochs: 3)
      end)

    assert [{0, %{"loss" => _}}, {1, none}, {2, none}] =
             for({:event, m, %{type: :epoch, epoch: e}} <- received(), do: {e, m})

    assert none == %{}
    assert [_, _] = String.split(log, "got no batches")
    assert log =~ "epoch 2 got no batches"
  end

  test "a learning rate that another handler changes is a change of the training" do
    %{data: data, model: model} = tiny()

    model
    |> Axon.Loop.trainer(:binary_cross_entropy, Polaris.Optimizers.adam(learning_rate: 0.01),
      log: 0,
      seed: 0
    )
    |> Tycho.Axon.attach(run: "plateau", every: 1)
    |> Axon.Loop.reduce_lr_on_plateau("loss", mode: fn _ -> false end, patience: 1, factor: 0.5)
    |> Axon.Loop.run(data, Axon.ModelState.empty(), epochs: 8)

    all = received()
    assert [start] = for({:event, _, %{type: :start} = meta} <- all, do: meta.learning_rate)

    changes =
      for {:event, _, %{type: :change} = meta} <- all,
          do: {meta.change, meta.previous, meta.value}

    assert [{:learning_rate, ^start, half}, _ | _] = changes
    assert_in_delta half, 0.005, 1.0e-8

    # Each from where the one before left it.
    for [{_, _, a}, {_, b, _}] <- Enum.chunk_every(changes, 2, 1, :discard), do: assert(a == b)
  end

  defp received do
    receive do
      {:event, _, _} = event -> [event | received()]
    after
      0 -> []
    end
  end
end
