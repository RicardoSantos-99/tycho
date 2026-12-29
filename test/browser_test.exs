Code.require_file("support/broken_training.exs", __DIR__)

defmodule Tycho.BrowserTest do
  # Every widget's JavaScript, run in a real browser (headless Chrome): each widget is
  # fed real events, then opened twice in one page, as Tycho.Report pages are built:
  #   * "live": its first payload, then every event it sent afterwards, in order, as
  #     Livebook delivers them while a training goes on;
  #   * "last": its payload at the end, as when a notebook is opened again.
  # The page records errors (thrown, rejected, console.error), whether each widget drew
  # something, and what each of its tabs says. Run with `mix test --include browser`; CI runs it.
  use ExUnit.Case, async: false

  import Kino.Test

  alias Tycho.Kino, as: K

  @moduletag :browser
  @moduletag :tmp_dir
  @moduletag timeout: 600_000

  setup :configure_livebook_bridge

  # Widgets whose text depends on more than the events: the clock, a process still
  # answering, the files on disk; the race plays its steps as an animation, so two
  # copies of it can be caught a step apart.
  @own_pace [:race]

  test "every widget draws, from its first payload and events, and from its last", %{
    tmp_dir: dir
  } do
    {x, _} = Nx.Random.uniform(Nx.Random.key(11), -1.0, 1.0, shape: {120, 2})
    y = Nx.add(Nx.greater(x[[.., 0]], 0), Nx.greater(x[[.., 1]], 0)) |> Nx.as_type(:s64)
    y1 = Nx.equal(Nx.new_axis(y, 1), Nx.iota({1, 3})) |> Nx.as_type(:f32)
    classes = ~w(none one both)

    model =
      Axon.input("x", shape: {nil, 2})
      |> Axon.dense(8, activation: :tanh)
      |> Axon.dense(3, activation: :softmax)

    id = &{:browser_test, &1}
    loss = :categorical_cross_entropy

    data =
      Stream.zip(
        Nx.to_batched(x, 20, leftover: :discard),
        Nx.to_batched(y1, 20, leftover: :discard)
      )

    trainer = fn v ->
      optimizer = Polaris.Optimizers.adam(learning_rate: v[:learning_rate] || 0.05)

      model
      |> Axon.Loop.trainer(loss, optimizer, log: 0, seed: 0)
      |> Axon.Loop.metric(:accuracy)
    end

    # Branches of "w" after its first epoch.
    fork = Tycho.Fork.start(run: "w", build: trainer, data: data)
    Tycho.Fork.fork(fork, [[learning_rate: 0.01]], at: 0)
    # And an experiment: a change against placebo branches, after epoch 1.
    Tycho.WhatIf.ask(fork, [learning_rate: 0.005], at: 1, epochs: 1, seeds: 3)

    # Widgets that watch a training.
    training = [
      health: K.Health.new(id: id.(:health), run: "w"),
      histograms: K.Histograms.new(model, id: id.(:histograms), run: "w"),
      gradient_flow: K.GradientFlow.new(model, id: id.(:gradient_flow), run: "w"),
      performance: K.Performance.new(id: id.(:performance), run: "w"),
      curves: K.Curves.new(id: id.(:curves), run: "w"),
      compare: K.Compare.new(id: id.(:compare)),
      graph: K.Graph.new(model, id: id.(:graph), run: "w"),
      progress: K.Progress.new(id: id.(:progress), run: "w"),
      confusion: K.Confusion.new(model, x, y, classes: classes, id: id.(:confusion), run: "w"),
      decision: K.Decision.new(model, x, y, id: id.(:decision), run: "w"),
      embeddings: K.Embeddings.new(model, x, y, id: id.(:embeddings), run: "w"),
      examples: K.Examples.new(model, x, y, classes: classes, id: id.(:examples), run: "w"),
      calibration:
        K.Calibration.new(model, x, y, classes: classes, id: id.(:calibration), run: "w"),
      calibration_class:
        K.Calibration.new(model, x, y, class: 1, id: id.(:calibration_class), run: "w"),
      threshold:
        K.Threshold.new(model, x, y,
          classes: classes,
          class: "both",
          cost: {5, 1},
          id: id.(:threshold),
          run: "w"
        ),
      slices:
        K.Slices.new(model, x, y,
          classes: classes,
          features: ["a", "b"],
          by: [:class, {:feature, "a"}],
          group: {"set", for(i <- 0..119, do: div(i, 3))},
          min_size: 5,
          id: id.(:slices),
          run: "w"
        ),
      diagnosis: K.Diagnosis.new(id: id.(:diagnosis), run: "w", on: %{"plateau" => :checkpoint}),
      fork: K.Fork.new(fork, variants: [[[learning_rate: 0.2]]]),
      what_if:
        K.WhatIf.new(fork,
          changes: [[learning_rate: 0.005], [learning_rate: 0.2]],
          model: model,
          examples: {x, y},
          classes: classes
        ),
      attribution:
        K.Attribution.new(model, x,
          y: y,
          classes: classes,
          examples: 3,
          id: id.(:attribution),
          run: "w"
        ),
      landscape:
        K.Landscape.new(model, x, y1, loss: loss, resolution: 5, id: id.(:landscape), run: "w"),
      sharpness:
        K.Sharpness.new(model, x, y1, loss: loss, directions: 2, id: id.(:sharpness), run: "w"),
      samples:
        K.Samples.new(fn state -> Axon.predict(model, state, x[0..2]) end,
          id: id.(:samples),
          run: "w"
        )
    ]

    # A convolutional network, attention weights, data, a race, a search, a population.
    conv_model =
      Axon.input("x", shape: {nil, 6, 6, 1})
      |> Axon.conv(2, kernel_size: 3, activation: :relu)
      |> Axon.flatten()
      |> Axon.dense(3, activation: :softmax)

    {conv_x, _} = Nx.Random.uniform(Nx.Random.key(3), shape: {20, 6, 6, 1})
    conv_y = Nx.iota({20}) |> Nx.remainder(3)
    {raw, _} = Nx.Random.uniform(Nx.Random.key(0), shape: {2, 2, 5, 5})
    attention = Nx.divide(raw, Nx.sum(raw, axes: [-1], keep_axes: true))

    # A bigger network on images (the neuron view as cells, the input drawn as the image)
    # and a residual one, drawn as a map.
    img_model =
      Axon.input("x", shape: {nil, 28, 28, 1})
      |> Axon.flatten()
      |> Axon.dense(32, activation: :relu)
      |> Axon.dense(10, activation: :softmax)

    {img_x, _} = Nx.Random.uniform(Nx.Random.key(5), shape: {12, 28, 28, 1})
    img_y = Nx.iota({12}) |> Nx.remainder(10)

    res_in = Axon.input("x", shape: {nil, 6, 6, 1})
    res_a = Axon.conv(res_in, 2, kernel_size: 3, padding: :same, activation: :relu)
    res_b = Axon.conv(res_a, 2, kernel_size: 3, padding: :same)

    res_model =
      Axon.add(res_a, res_b)
      |> Axon.relu()
      |> Axon.flatten()
      |> Axon.dense(3, activation: :softmax)

    # A regression: a number from the same points.
    reg_y = x |> Nx.dot(Nx.tensor([1.5, -0.5])) |> Nx.add(Nx.sin(Nx.multiply(x[[.., 0]], 6)))

    reg_model =
      Axon.input("x", shape: {nil, 2}) |> Axon.dense(8, activation: :tanh) |> Axon.dense(1)

    # A target 40 times too large in the data: a loss spike, every epoch.
    {fx, fkey} = Nx.Random.normal(Nx.Random.key(1), shape: {640, 2})
    {noise, _} = Nx.Random.normal(fkey, 0.0, 0.05, shape: {640, 1})
    fy = fx |> Nx.dot(Nx.tensor([[2.0], [-1.0]])) |> Nx.add(noise)
    fy = Nx.put_slice(fy, [485, 0], Nx.multiply(fy[485..485], 40))

    fl_model =
      Axon.input("x", shape: {nil, 2}) |> Axon.dense(8, activation: :tanh) |> Axon.dense(1)

    # Texts: x holds the ids of their words, and each widget shows the sentences. One row of
    # the ids is a different text, one text is cut to fit, and one is not cut at its spaces.
    words = ~w(_ ? a film good awful so long not very)
    said = fn i -> for j <- 0..rem(i, 7), do: Enum.at(words, 2 + rem(i * (j + 1) + j, 8)) end
    text = for i <- 0..79, do: Enum.join(said.(i), " ")
    text = List.replace_at(text, 9, Enum.at(text, 9) <> " unheard")
    id_of = words |> Enum.with_index() |> Map.new()

    tx =
      for t <- text do
        ids = t |> String.split() |> Enum.map(&Map.get(id_of, &1, 1)) |> Enum.take(6)
        ids ++ List.duplicate(0, 6 - length(ids))
      end
      |> Nx.tensor(type: :s32)

    ty = Nx.tensor(for t <- text, do: if(t =~ "good", do: 1, else: 0))
    tc = ["no", "yes"]

    text_model =
      Axon.input("ids", shape: {nil, 6})
      |> Axon.embedding(10, 4)
      |> Axon.nx(&Nx.mean(&1, axes: [1]))
      |> Axon.dense(2, activation: :softmax)

    text_reg =
      Axon.input("ids", shape: {nil, 6})
      |> Axon.embedding(10, 4)
      |> Axon.nx(&Nx.mean(&1, axes: [1]))
      |> Axon.dense(1)

    of_text = fn kind, opts -> [text: text, id: id.(kind), run: "tx"] ++ opts end
    bare = [id: id.(:text_ids), run: "tx", examples: 2]
    uncut = &Enum.map(&1, fn t -> String.replace(t, "film", "fil m") end)

    texts = [
      text_confusion: K.Confusion.new(text_model, tx, ty, of_text.(:text_confusion, classes: tc)),
      text_embeddings: K.Embeddings.new(text_model, tx, ty, of_text.(:text_embeddings, [])),
      text_examples: K.Examples.new(text_model, tx, ty, of_text.(:text_examples, classes: tc)),
      text_slices:
        K.Slices.new(
          text_model,
          tx,
          ty,
          of_text.(:text_slices, by: [:class, :length, {:word, ["good", "not"]}], min_size: 5)
        ),
      text_attribution:
        K.Attribution.new(text_model, tx, of_text.(:text_attribution, y: ty, classes: tc)),
      text_ids: K.Attribution.new(text_model, tx, bare),
      text_uncut:
        K.Attribution.new(text_model, tx, [text: uncut.(text), id: id.(:text_uncut)] ++ bare)
    ]

    # Fourteen classes, one with a name of markup: more than the colors there are, and more
    # than a matrix of large cells or a table of probabilities holds. And people who are in
    # both sets.
    many = ["<b>zero</b>"] ++ for(c <- 1..13, do: "kind #{c}")
    my = for(i <- 0..119, do: rem(i, 14)) |> Nx.tensor()

    many_model =
      Axon.input("x", shape: {nil, 2})
      |> Axon.dense(8, activation: :tanh)
      |> Axon.dense(14, activation: :softmax)

    of_many = &[classes: many, id: id.(&1), run: "many"]
    who = for i <- 0..119, do: "p#{div(i, 4)}"

    many_classes = [
      many_confusion: K.Confusion.new(many_model, x, my, of_many.(:many_confusion)),
      many_embeddings: K.Embeddings.new(many_model, x, my, of_many.(:many_embeddings)),
      many_examples: K.Examples.new(many_model, x, my, of_many.(:many_examples)),
      many_slices: K.Slices.new(many_model, x, my, [min_size: 5] ++ of_many.(:many_slices))
    ]

    # Images of which one is almost another.
    {near_x, _} = Nx.Random.normal(Nx.Random.key(8), shape: {500, 4})
    waves = for a <- 1..4, do: for(y <- 0..7, x <- 0..7, do: :math.cos(a * y / 3 + x / a))
    near_x = near_x |> Nx.dot(Nx.tensor(waves)) |> Nx.reshape({500, 8, 8, 1})
    near_test = Nx.concatenate([Nx.add(near_x[3..3], 0.5), Nx.multiply(near_x[8..8], 3)])

    # A series that repeats every twelve hours, in windows of 24 hours and the next three.
    series = for k <- 0..199, do: 5 + 2 * :math.sin(k * :math.pi() / 6) + rem(k * k, 7) / 10
    windows = Enum.chunk_every(series, 27, 1, :discard)
    cast_x = windows |> Enum.map(&Enum.take(&1, 24)) |> Nx.tensor()
    cast_y = windows |> Enum.map(&Enum.drop(&1, 24)) |> Nx.tensor()

    cast_times =
      for i <- 0..(length(windows) - 1), do: DateTime.from_unix!(1_700_000_000 + i * 3600)

    cast_model = Axon.input("x", shape: {nil, 24}) |> Axon.dense(3)
    cast_one = Axon.input("x", shape: {nil, 24}) |> Axon.dense(1)

    # Three labels a row: the rows have none of them, some or all.
    {several_x, _} = Nx.Random.normal(Nx.Random.key(9), shape: {120, 4})
    several_y = Nx.greater(several_x[[.., 0..2]], Nx.tensor([[0.0, 0.8, 1.2]]))
    several = Axon.input("x", shape: {nil, 4}) |> Axon.dense(3, activation: :sigmoid)

    # Models that copy their input, of columns, of a series and of images.
    copier = Axon.input("x", shape: {nil, 4}) |> Axon.dense(2) |> Axon.dense(4)
    copies_steps = Axon.input("x", shape: {nil, 12, 2}) |> Axon.dense(3) |> Axon.dense(2)
    copies_images = Axon.input("x", shape: {nil, 6, 6, 1}) |> Axon.dense(2) |> Axon.dense(1)
    {steps_x, _} = Nx.Random.normal(Nx.Random.key(4), shape: {30, 12, 2})

    others = [
      threshold_two:
        K.Threshold.new(text_model, tx, ty, classes: tc, id: id.(:threshold_two), run: "tx"),
      data_near: K.Data.new(near_x, test: near_test, near: true),
      data_groups:
        K.Data.new(x, my,
          classes: many,
          test: {x[0..29], my[0..29]},
          group: {"person", who},
          test_group: Enum.take(who, 30)
        ),
      text_regression:
        K.Regression.new(
          text_reg,
          tx,
          Nx.as_type(ty, :f32),
          text: text,
          id: id.(:text_regression),
          run: "txr"
        ),
      text_data:
        K.Data.new(tx, ty, text: text, test: {tx[0..9], ty[0..9]}, test_text: Enum.take(text, 10)),
      text_versus:
        [a: for(i <- 0..79, do: rem(i, 2)), b: for(i <- 0..79, do: rem(div(i, 3), 2))]
        |> Tycho.Versus.compare(text: text, by: [:length])
        |> K.Versus.new(),
      text_versus_loss:
        [a: for(i <- 0..79, do: 1 + rem(i, 7) / 9), b: for(i <- 0..79, do: 1 + rem(i, 5) / 9)]
        |> Tycho.Versus.compare(text: text)
        |> K.Versus.new(),
      flight:
        K.Flight.new(run: "fl", model: fl_model, loss: :mean_squared_error, id: id.(:flight)),
      # The loss spikes of a training in Python, taken apart where it trained.
      flight_events: K.Flight.new(run: "pyfl", id: id.(:flight_events)),
      # The examples of a training whose predictions come with its events (from Python).
      examples_events: K.Examples.new(run: "ev", classes: classes, id: id.(:examples_events)),
      # The experiments a training runs itself (Run.what_if in Python), from their events.
      what_if_events:
        K.WhatIf.new(run: "pyw", changes: [[learning_rate: 0.05]], id: id.(:what_if_events)),
      regression:
        K.Regression.new(reg_model, x, reg_y,
          features: ["a", "b"],
          target: "price",
          id: id.(:regression),
          run: "r"
        ),
      # A series of a day of 12 steps, three steps ahead.
      forecast:
        K.Forecast.new(cast_model, cast_x, cast_y,
          times: cast_times,
          target: "<b>rides</b>",
          id: id.(:forecast),
          run: "fc"
        ),
      # One step ahead, and nothing known of when.
      forecast_plain:
        K.Forecast.new(cast_one, cast_x, cast_y[[.., 0]], id: id.(:forecast_plain), run: "fc1"),
      labels:
        K.Labels.new(several, several_x, several_y,
          labels: ["<b>dog</b>", "car", "tree"],
          text: &"row #{Float.round(hd(&1), 2)} <i>",
          id: id.(:labels),
          run: "lb"
        ),
      anomaly:
        K.Anomaly.new(copier, several_x,
          anomalies: Nx.greater(several_x[[.., 0]], 1.2),
          features: ["<b>amount</b>", "hour", "days", "age"],
          id: id.(:anomaly),
          run: "an"
        ),
      anomaly_steps:
        K.Anomaly.new(copies_steps, steps_x,
          features: ["<b>pump</b>", "valve"],
          id: id.(:anomaly_steps),
          run: "ans"
        ),
      anomaly_images: K.Anomaly.new(copies_images, conv_x, id: id.(:anomaly_images), run: "ani"),
      data_labels:
        K.Data.new(several_x, several_y, classes: ["<b>dog</b>", "car", "tree"], samples: 100),
      data_regression: K.Data.new(x, reg_y, test: {x[0..29], reg_y[0..29]}),
      conv:
        K.Conv.new(conv_model, conv_x,
          y: conv_y,
          examples: 4,
          classes: classes,
          id: id.(:conv),
          run: "c"
        ),
      attention:
        K.Attention.new({attention[0] |> Nx.new_axis(0), attention[1] |> Nx.new_axis(0)},
          tokens: ~w(the cat sat on it)
        ),
      data: K.Data.new(x, y, test: {x[0..29], y[0..29]}),
      graph_image:
        K.Graph.new(img_model, inputs: img_x, labels: img_y, id: id.(:graph_image), run: "g"),
      graph_map: K.Graph.new(res_model, view: :map, id: id.(:graph_map), run: "res"),
      race: K.Race.new(:himmelblau, [sgd: 0.01, adam: 0.1], steps: 40),
      search: K.Search.new(id: id.(:search)),
      seeds: K.Seeds.new(id: id.(:seeds)),
      versus:
        [
          a: List.duplicate(1.0, 30),
          b: for(i <- 0..29, do: if(i < 20, do: 0.2 + i / 100, else: 1.5))
        ]
        |> Tycho.Versus.compare(by: [{"half", for(i <- 0..29, do: div(i, 15))}])
        |> K.Versus.new(),
      versus_seeds:
        [
          a: for(s <- 1..3, do: for(i <- 0..29, do: 1 + s / 10 + rem(i, 3) / 5)),
          b: for(s <- 1..3, do: for(i <- 0..29, do: 1.3 - s / 10 + rem(i, 4) / 5))
        ]
        |> Tycho.Versus.compare(by: [{"half", for(i <- 0..29, do: div(i, 15))}], paired: true)
        |> K.Versus.new(),
      versus_runs:
        [
          a: for(i <- 0..29, do: rem(i, 2)),
          b: for(s <- 2..9, do: for(i <- 0..29, do: div(rem(i, s), s - 1)))
        ]
        |> Tycho.Versus.compare()
        |> K.Versus.new(),
      generations: K.Generations.new(id: id.(:generations), range: {0, 1})
    ]

    widgets = training ++ texts ++ many_classes ++ others
    first = Map.new(widgets, fn {kind, w} -> {kind, connect(w, nil, 30_000)} end)
    flush()

    # The events.
    Tycho.record(Path.join(dir, "run.tycho"), run: "w", model: model, data: x)

    # A change of learning rate and a checkpoint asked while it trains.
    trainer.(%{})
    |> Axon.Loop.handle_event(:iteration_completed, fn st ->
      if st.epoch == 1 and st.iteration == 1 do
        Tycho.Control.change("w", {:learning_rate_by, 0.5})
        Tycho.Control.change("w", :checkpoint)
      end

      {:continue, st}
    end)
    |> Tycho.Axon.attach(
      run: "w",
      every: 2,
      model: model,
      loss: loss,
      validation: {x, y1},
      gradients: {x[0..31], y1[0..31]},
      checkpoint: true
    )
    |> Axon.Loop.run(data, Axon.ModelState.empty(), epochs: 3)

    Tycho.Fork.await(fork, 60_000)
    # The fork widgets poll its process: a few rounds before reading their events (the
    # what-if widget runs the branches on the examples once they end).
    Process.sleep(2_000)

    {init, _} = Axon.build(conv_model, seed: 0)
    conv_state = init.(Nx.template({1, 6, 6, 1}, :f32), Axon.ModelState.empty())
    Tycho.emit(%{}, %{type: :start, run: "c", epoch: 0, params: conv_state.data})
    Tycho.emit(%{"loss" => 1.0}, %{type: :epoch, run: "c", epoch: 0, params: conv_state.data})

    # Two epochs of made-up weights: the second moved a little from the first.
    bump = fn params ->
      Map.new(params, fn {layer, ps} ->
        {layer, Map.new(ps, fn {k, t} -> {k, Nx.add(t, 0.01)} end)}
      end)
    end

    for {m, template, run} <- [
          {img_model, {1, 28, 28, 1}, "g"},
          {res_model, {1, 6, 6, 1}, "res"},
          {many_model, {1, 2}, "many"},
          {cast_model, {1, 24}, "fc"},
          {cast_one, {1, 24}, "fc1"},
          {several, {1, 4}, "lb"},
          {copier, {1, 4}, "an"},
          {copies_steps, {1, 12, 2}, "ans"},
          {copies_images, {1, 6, 6, 1}, "ani"}
        ] do
      {init_fn, _} = Axon.build(m, seed: 0)
      params = init_fn.(Nx.template(template, :f32), Axon.ModelState.empty()).data
      Tycho.emit(%{}, %{type: :start, run: run, epoch: 0, params: params})
      Tycho.emit(%{"loss" => 1.0}, %{type: :epoch, run: run, epoch: 0, params: params})
      Tycho.emit(%{"loss" => 0.9}, %{type: :epoch, run: run, epoch: 1, params: bump.(params)})
    end

    reg_model
    |> Axon.Loop.trainer(:mean_squared_error, Polaris.Optimizers.adam(learning_rate: 0.05),
      log: 0,
      seed: 0
    )
    |> Tycho.Axon.attach(run: "r")
    |> Axon.Loop.run(
      Stream.zip(
        Nx.to_batched(x, 20, leftover: :discard),
        Nx.to_batched(Nx.new_axis(reg_y, 1), 20, leftover: :discard)
      ),
      Axon.ModelState.empty(),
      epochs: 3
    )

    fl_model
    |> Axon.Loop.trainer(:mean_squared_error, Polaris.Optimizers.adam(learning_rate: 0.01),
      log: 0,
      seed: 0
    )
    |> Tycho.Axon.attach(run: "fl", flight: [keep: 1])
    |> Axon.Loop.run(
      Tycho.Flight.batches(Stream.zip(Nx.to_batched(fx, 16), Nx.to_batched(fy, 16))),
      Axon.ModelState.empty(),
      epochs: 2
    )

    for {m, run} <- [{text_model, "tx"}, {text_reg, "txr"}] do
      {init_fn, _} = Axon.build(m, seed: 0)
      params = init_fn.(Nx.template({1, 6}, :s32), Axon.ModelState.empty()).data
      Tycho.emit(%{}, %{type: :start, run: run, epoch: 0, params: params})
      Tycho.emit(%{"loss" => 1.0}, %{type: :epoch, run: run, epoch: 0, params: params})
      Tycho.emit(%{"loss" => 0.9}, %{type: :epoch, run: run, epoch: 1, params: bump.(params)})
    end

    what_if_events()
    flight_events()

    for epoch <- 0..3 do
      {probs, _} = Nx.Random.uniform(Nx.Random.key(epoch), shape: {40, 3})
      probs = Nx.divide(probs, Nx.sum(probs, axes: [1], keep_axes: true))
      Tycho.Examples.emit(probs, y[0..39], run: "ev", epoch: epoch)
    end

    Tycho.Search.run(
      %{lr: {:log, 1.0e-3, 1.0}, act: [:relu, :tanh]},
      fn config, run ->
        for epoch <- 0..2 do
          Tycho.emit(%{"loss" => config.lr * (3 - epoch)}, %{
            type: :epoch,
            run: run,
            epoch: epoch
          })
        end
      end,
      trials: 4,
      id: "s"
    )

    Tycho.Seeds.run(
      [adam: 0.8, sgd: 1.0],
      fn base, seed, run ->
        for epoch <- 0..2 do
          loss = base / (epoch + 1) + seed / 50 + if(base == 1.0 and seed == 2, do: -0.3, else: 0)
          Tycho.emit(%{"loss" => loss}, %{type: :epoch, run: run, epoch: epoch})
        end
      end,
      seeds: 4,
      id: "sd"
    )

    for g <- 0..4 do
      Tycho.Genetic.generation(g, Enum.map(1..30, &(&1 / 30 * g / 4)),
        population: Nx.iota({30, 5})
      )
    end

    %Kino.Layout{items: [runs | _]} = K.Runs.new(dir, id: id.(:runs))
    widgets = widgets ++ [runs: runs]
    first = Map.put(first, :runs, connect(runs, nil, 30_000))

    # A check of data can take longer than the silence `collect` waits for.
    for {kind, w} <- widgets, match?(%{status: "checking"}, first[kind]), do: checked(w)

    events = collect(Map.new(widgets, fn {kind, w} -> {w.ref, kind} end))
    last = Map.new(widgets, fn {kind, w} -> {kind, connect(w, nil, 30_000)} end)

    for {kind, _} <- widgets, do: Tycho.stop(id.(kind))
    Tycho.Fork.close(fork)

    result = browse(dir, widgets, first, last, events)

    assert result["errors"] == [], Enum.join(result["errors"], "\n\n")

    for {kind, _} <- widgets, variant <- ["live", "last"] do
      key = "#{kind}-#{variant}"
      w = result["widgets"][key]
      assert w, "#{key} was not started"

      assert w["complaint"] == nil, "#{key} says: #{w["complaint"]}"

      assert w["painted"] > 0 or w["svgs"] > 0 or w["text"] > 0,
             "#{key} drew nothing: #{inspect(w)}"

      if w["canvases"] > 0 and kind not in [:progress] do
        assert w["painted"] > 0, "#{key} left its canvases blank: #{inspect(w)}"
      end
    end

    # The widgets that follow a training did receive its events, and show them.
    for kind <-
          (Keyword.keys(training ++ texts ++ many_classes) -- [:samples]) ++
            [:regression, :text_regression, :seeds, :graph_image, :graph_map] ++
            [:forecast, :forecast_plain, :labels, :anomaly, :anomaly_steps, :anomaly_images] do
      live = result["widgets"]["#{kind}-live"]
      assert live["events"] > 0, "#{kind} got no events"
      refute live["waiting"], "#{kind} got its events but still waits: #{live["content"]}"
    end

    # The sentences, where the widget shows any before a click.
    for kind <- Keyword.keys(texts) ++ [:text_regression, :text_data, :text_versus],
        kind not in [:text_confusion, :text_embeddings, :text_ids] do
      content = result["widgets"]["#{kind}-last"]["content"]
      assert content =~ ~r/(good|awful|so|long|film)/, "#{kind} shows no sentence: #{content}"
    end

    content = &result["widgets"]["#{&1}-last"]["content"]
    assert content.(:many_confusion) =~ "Most often confused"
    for kind <- [:many_confusion, :many_embeddings], do: assert(content.(kind) =~ "<b>zero</b>")
    assert content.(:forecast) =~ ~r/Forecast of <b>rides<.b>.*the value 12 hours before/
    assert content.(:forecast_plain) =~ "1 step ahead"
    assert content.(:data_labels) =~ ~r/labels a row in training.*<b>dog<.b>/s
    assert content.(:labels) =~ ~r/3 labels, 120 rows.*<b>dog<.b>.*most surely wrong.*<i>/s
    assert content.(:anomaly) =~ ~r/120 rows, \d+ anomalies.*<b>amount<.b>.*up close/s
    assert content.(:anomaly_steps) =~ ~r/30 rows .*<b>pump<.b>.*its copy.*step \d/s
    assert content.(:anomaly_images) =~ "where they differ, white the most"
    assert content.(:data_near) =~ "Test images that look almost the same as a training one"
    tab = &result["widgets"]["#{&1}-last"]["tabs"][&2]
    assert tab.(:data_near, "dups") =~ "2 test images (100.0%) look almost the same"
    assert tab.(:data_near, "dups") =~ ~r/Almost the same image.*test 0 .*train 3/
    assert tab.(:data_groups, "dups") =~ "with rows in the training set too"
    assert content.(:data_groups) =~ "The same person in train and test"

    # Epochs from 1: of three, forked after the first; the experiment after the second.
    assert content.(:fork) =~ ~r/learning_rate=0\.01 \S+ 1 3 /
    assert content.(:what_if) =~ "learning_rate=0.005, from epoch 2,"

    # Fed event by event, a widget ends where the same widget opened at the end starts.
    differ =
      for {kind, _} <- widgets,
          kind not in @own_pace,
          live = result["widgets"]["#{kind}-live"]["content"],
          last = result["widgets"]["#{kind}-last"]["content"],
          live != last,
          do: "#{kind}:\n  live: #{live}\n  last: #{last}"

    assert differ == [], Enum.join(differ, "\n\n")
  end

  # "live" here goes on to the epoch where the training is well again, and "last" is what a
  # page shows that opens while it is broken.
  test "a training that turns into NaN breaks no widget's page", %{tmp_dir: dir} do
    models = Tycho.BrokenTraining.models()

    followed =
      for {kind, model, new} <- Tycho.BrokenTraining.widgets(models),
          %Kino.JS.Live{} = w <- [new.(id: {:broken, kind}, run: "broken #{model}")],
          do: {kind, w}

    first = Map.new(followed, fn {kind, w} -> {kind, connect(w, nil, 30_000)} end)
    flush()
    for {name, model} <- models, do: Tycho.BrokenTraining.breaks(model, "broken #{name}")
    Process.sleep(1_000)
    last = Map.new(followed, fn {kind, w} -> {kind, connect(w, nil, 30_000)} end)
    for {name, model} <- models, do: Tycho.BrokenTraining.recovers(model, "broken #{name}")

    events = collect(Map.new(followed, fn {kind, w} -> {w.ref, kind} end))
    for {kind, _, _} <- Tycho.BrokenTraining.widgets(models), do: Tycho.stop({:broken, kind})
    result = browse(dir, followed, first, last, events)

    assert result["errors"] == [], Enum.join(result["errors"], "\n\n")

    for {key, w} <- result["widgets"] do
      assert w["painted"] > 0 or w["svgs"] > 0 or w["text"] > 0, "#{key} drew nothing"

      # What is wrong, in words, and not where the arithmetic failed.
      refute w["content"] =~ ~r/no function clause|bad argument|protocol|badarith/,
             "#{key}: #{w["content"]}"

      # The weights of 1.0e30 of one epoch, and not all their digits.
      refute w["content"] =~ ~r/\d{13}|e\+?\d+B/, "#{key}: #{w["content"]}"
    end

    for {kind, _} <- followed do
      w = result["widgets"]["#{kind}-live"]
      assert w["complaint"] == nil, "#{kind} still says: #{w["complaint"]}"
    end

    broken = &result["widgets"]["#{&1}-last"]["content"]
    assert broken.(:progress) =~ ~r/loss NaN.*val loss NaN/
    assert broken.(:histograms) =~ "mean NaN"

    for kind <- ~w(confusion calibration threshold embeddings examples attribution),
        do: assert(broken.(kind) =~ "diverge", "#{kind} says nothing: #{broken.(kind)}")

    assert result["widgets"]["landscape-live"]["content"] =~
             "Left out (weights NaN, infinite or too large): epoch 3, epoch 4, epoch 5, epoch 6, epoch 7."
  end

  # The epochs come at once, so that what a widget draws of the good ones, held back a moment,
  # comes after what it says of the bad ones: the page has to go on saying it.
  test "a training that ends in NaN: an open page says what one opened then does", %{
    tmp_dir: dir
  } do
    models = Tycho.BrokenTraining.models()

    followed =
      for {kind, model, new} <- Tycho.BrokenTraining.widgets(models),
          %Kino.JS.Live{} = w <- [new.(id: {:ends, kind}, run: "ends #{model}")],
          do: {kind, w}

    first = Map.new(followed, fn {kind, w} -> {kind, connect(w, nil, 30_000)} end)
    flush()
    for {name, model} <- models, do: Tycho.BrokenTraining.ends(model, "ends #{name}")
    events = collect(Map.new(followed, fn {kind, w} -> {w.ref, kind} end))
    last = Map.new(followed, fn {kind, w} -> {kind, connect(w, nil, 30_000)} end)
    for {kind, _, _} <- Tycho.BrokenTraining.widgets(models), do: Tycho.stop({:ends, kind})
    result = browse(dir, followed, first, last, events)
    assert result["errors"] == [], Enum.join(result["errors"], "\n\n")
    says = &result["widgets"]["#{&1}-#{&2}"]["content"]

    differ =
      for {kind, _} <- followed,
          says.(kind, "live") != says.(kind, "last"),
          do: "#{kind}:\n  live: #{says.(kind, "live")}\n  last: #{says.(kind, "last")}"

    assert differ == [], Enum.join(differ, "\n\n")

    for page <- ~w(live last) do
      assert says.(:calibration, page) =~
               "Could not measure: the probabilities are not all numbers"

      assert says.(:threshold, page) =~ "Could not measure"
      assert says.(:examples, page) =~ "Epochs 3 to 5 are left out: their predictions are not"
      assert says.(:sharpness, page) =~ "is not a number"
      refute says.(:sharpness, page) =~ "waiting for a run"

      for kind <- [:slices, :number_slices] do
        assert says.(kind, page) =~ "No slices to search for: the last epoch has no error"
        refute says.(kind, page) =~ "No slice found"
      end

      assert says.(:forecast, page) =~ "No error to measure: the predictions of this epoch"
      assert says.(:labels, page) =~ "Nothing to measure: the predictions of this epoch"
      assert says.(:anomaly, page) =~ "Nothing to measure: the copies of this epoch"
      assert says.(:regression, page) =~ "No errors to list: no prediction of the last epoch"
    end
  end

  # The page was open when the cell ran again: it ends up as one opened after it.
  test "a training that starts again, under the same name, on an open page", %{tmp_dir: dir} do
    models = Tycho.BrokenTraining.models()

    followed =
      for {kind, model, new} <- Tycho.BrokenTraining.widgets(models),
          %Kino.JS.Live{} = w <- [new.(id: {:again, kind}, run: "again #{model}")],
          do: {kind, w}

    train = fn seed, epochs ->
      for {name, model} <- models do
        params = Tycho.BrokenTraining.params(model, seed)
        meta = %{run: "again #{name}", epochs: epochs, params: params, gradients: params}
        Tycho.emit(%{}, Map.put(meta, :type, :start))

        for e <- 0..(epochs - 1) do
          numbers = %{"loss" => seed / (e + 1), "validation_loss" => seed / (e + 2)}
          step = Map.drop(meta, [:params, :gradients])
          Tycho.emit(numbers, Map.merge(step, %{type: :step, step: e + 1, epoch: e}))
          Tycho.emit(numbers, Map.merge(meta, %{type: :epoch, epoch: e}))
          Process.sleep(100)
        end

        Tycho.emit(%{}, %{type: :done, run: "again #{name}", epoch: epochs - 1})
      end
    end

    train.(3, 4)
    kinds = Map.new(followed, fn {kind, w} -> {w.ref, kind} end)
    collect(kinds)
    first = Map.new(followed, fn {kind, w} -> {kind, connect(w, nil, 30_000)} end)
    flush()
    train.(7, 2)
    events = collect(kinds)
    last = Map.new(followed, fn {kind, w} -> {kind, connect(w, nil, 30_000)} end)
    for {kind, _, _} <- Tycho.BrokenTraining.widgets(models), do: Tycho.stop({:again, kind})
    result = browse(dir, followed, first, last, events)
    assert result["errors"] == [], Enum.join(result["errors"], "\n\n")

    differ =
      for {kind, _} <- followed,
          kind not in @own_pace,
          live = result["widgets"]["#{kind}-live"],
          last = result["widgets"]["#{kind}-last"],
          live["content"] != last["content"],
          do: "#{kind}:\n  live: #{live["content"]}\n  last: #{last["content"]}"

    assert differ == [], Enum.join(differ, "\n\n")
  end

  test "the gradient of a long training fits the page, and says what its gray is", %{
    tmp_dir: dir
  } do
    grads = fn a, b ->
      %{"a" => %{"kernel" => Nx.tensor([[a]])}, "b" => %{"kernel" => Nx.tensor([[b]])}}
    end

    widgets =
      for {kind, epochs} <- [long: 1500, short: 3] do
        w = K.GradientFlow.new(id: {:wide, kind}, run: "wide #{kind}")
        {kind, w, epochs}
      end

    first = Map.new(widgets, fn {kind, w, _} -> {kind, connect(w, nil, 30_000)} end)

    for {kind, w, epochs} <- widgets, e <- 0..(epochs - 1) do
      zero = if kind == :short, do: 0.0, else: 0.5
      meta = %{run: "wide #{kind}", type: :epoch, epoch: e, gradients: grads.(zero, 1.0)}
      Tycho.emit(%{}, meta)
      # A widget left behind skips epochs: here it sees them all.
      if rem(e, 20) == 19, do: caught_up(w, e)
    end

    events = collect(Map.new(widgets, fn {kind, w, _} -> {w.ref, kind} end))
    last = Map.new(widgets, fn {kind, w, _} -> {kind, connect(w, nil, 30_000)} end)
    for {kind, _, _} <- widgets, do: Tycho.stop({:wide, kind})
    result = browse(dir, for({kind, w, _} <- widgets, do: {kind, w}), first, last, events)

    assert result["errors"] == [], Enum.join(result["errors"], "\n\n")

    for variant <- ~w(live last) do
      long = result["widgets"]["long-#{variant}"]
      assert long["painted"] > 0 and not long["cut"]
      assert long["content"] =~ "2 layers · 1500 epochs"
      refute long["content"] =~ "exactly zero"
      # No model was given: nothing says which layer is the first.
      assert long["content"] =~ "The rows are in the order of their names"
      refute long["content"] =~ "toward the top"

      short = result["widgets"]["short-#{variant}"]
      assert short["content"] =~ "exactly zero"
      assert short["content"] =~ "Vanishing at epoch 3: a."
    end
  end

  test "twenty spikes fit the page, each a tab", %{tmp_dir: dir} do
    w = K.Flight.new(run: "many", id: {:many, :flight})
    first = %{many: connect(w, nil, 30_000)}

    for k <- 1..20 do
      Tycho.emit(%{"loss" => 9.0 + k}, %{
        type: :spike,
        run: "many",
        epoch: div(k, 4),
        step: 50 * k + 31,
        median: 1.0,
        ratio: 9.0 + k,
        window: for(i <- 1..50, do: 1.0 + rem(i, 5) / 10),
        flight: nil
      })
    end

    events = collect(%{w.ref => :many})
    last = %{many: connect(w, nil, 30_000)}
    Tycho.stop({:many, :flight})
    result = browse(dir, [many: w], first, last, events)

    assert result["errors"] == [], Enum.join(result["errors"], "\n\n")

    for variant <- ~w(live last) do
      many = result["widgets"]["many-#{variant}"]
      assert many["content"] =~ "many · 20 spikes"
      assert many["content"] =~ "step 1031 · ×29"
      # The tabs wrap: the last is in sight.
      refute many["cut"]
    end
  end

  test "a report draws every part, offline", %{tmp_dir: dir} do
    model =
      Axon.input("x", shape: {nil, 2})
      |> Axon.dense(4, activation: :relu)
      |> Axon.dense(1, activation: :sigmoid)

    {x, _} = Nx.Random.uniform(Nx.Random.key(5), -1.0, 1.0, shape: {64, 2})
    y = Nx.greater(x[[.., 0]], 0) |> Nx.as_type(:f32) |> Nx.new_axis(1)
    data = Stream.zip(Nx.to_batched(x, 16), Nx.to_batched(y, 16))

    model
    |> Axon.Loop.trainer(:binary_cross_entropy, Polaris.Optimizers.adam(learning_rate: 0.05),
      log: 0,
      seed: 0
    )
    |> Tycho.Axon.attach(
      run: "report",
      every: 1,
      model: model,
      loss: :binary_cross_entropy,
      validation: {x, y},
      gradients: {x, y},
      record: [path: dir, data: x, note: "checked in a browser"]
    )
    |> Axon.Loop.run(data, Axon.ModelState.empty(), epochs: 3)

    Process.sleep(100)
    [run] = Tycho.Runs.list(dir)
    html = Tycho.Report.html(run)
    assert html =~ ~s(<body>)
    path = Path.join(dir, "report.html")
    File.write!(path, String.replace(html, "<body>", ~s(<body data-test="true">), global: false))
    result = chrome(path)

    assert result["errors"] == [], Enum.join(result["errors"], "\n\n")

    assert Map.keys(result["widgets"]) |> Enum.sort() ==
             Enum.sort(~w(report diagnosis health performance histograms gradient_flow graph))

    for {key, w} <- result["widgets"] do
      assert w["complaint"] == nil, "#{key} says: #{w["complaint"]}"
      assert w["painted"] > 0 or w["svgs"] > 0 or w["text"] > 0, "#{key} drew nothing"
      if w["canvases"] > 0, do: assert(w["painted"] > 0, "#{key} left its canvases blank")
    end

    # The curves: by epoch (loss, accuracy... with validation) and by step.
    assert result["widgets"]["report"]["painted"] >= 2
  end

  test "a report says what became NaN, and the epochs a resumed run trained", %{tmp_dir: dir} do
    page = fn name, start, epochs ->
      path = Path.join(dir, "#{name}.tycho")
      Tycho.record(path, run: name)
      Tycho.emit(%{}, %{run: name, type: :start, epoch: start, epochs: 6})

      for {e, loss} <- epochs do
        Tycho.emit(%{"loss" => loss, "validation_loss" => 0.5}, %{
          run: name,
          type: :epoch,
          epoch: e
        })
      end

      Tycho.emit(%{}, %{run: name, type: :done, status: :completed, epoch: 5})
      Process.sleep(100)
      html = Tycho.Report.html(path, analyses: [])
      file = Path.join(dir, "#{name}.html")

      File.write!(
        file,
        String.replace(html, "<body>", ~s(<body data-test="true">), global: false)
      )

      result = chrome(file)
      assert result["errors"] == [], Enum.join(result["errors"], "\n\n")
      result["widgets"]["report"]["content"]
    end

    late = page.("late", 0, [{0, 1.0}, {1, 0.5}, {2, :nan}, {3, :nan}, {4, :nan}, {5, :nan}])
    assert late =~ "late completed NaN at epoch 3"
    assert late =~ "6 epochs"
    # The table: the last value, the best before, and when it was lost; the curve too.
    assert late =~ ~r/loss NaN 0\.5 epoch 2 NaN from epoch 3/
    assert late =~ "loss NaN from epoch 3"

    # Resumed after its third epoch: three epochs, to the end planned (the page counts
    # epochs from 1, the events from 0).
    resumed = page.("resumed", 3, [{3, 0.4}, {4, 0.3}, {5, 0.2}])
    assert resumed =~ "epochs 4 to 6"
    refute resumed =~ "of 6"
    refute resumed =~ "NaN"

    # Stopped after its first: one of the epochs planned.
    stopped = page.("stopped", 3, [{3, 0.4}])
    assert stopped =~ "epoch 4 of 6"
  end

  # The neurons are computed in the page, by network.js.
  test "the activations of the page are Axon's", %{tmp_dir: dir} do
    z = [-3.0, -1.2, -0.4, 0.0, 0.3, 1.0, 2.5, 7.0]

    wanted =
      for {name, opts} <- [
            linear: [],
            relu: [],
            relu6: [],
            leaky_relu: [],
            leaky_relu: [alpha: 0.3],
            elu: [],
            elu: [alpha: 0.5],
            celu: [alpha: 2.0],
            selu: [],
            gelu: [],
            silu: [],
            mish: [],
            sigmoid: [],
            hard_sigmoid: [],
            hard_sigmoid: [alpha: 0.1, beta: 0.4],
            hard_silu: [],
            hard_tanh: [],
            log_sigmoid: [],
            softplus: [],
            softsign: [],
            tanh: [],
            exp: [],
            softmax: [],
            log_softmax: []
          ] do
        out =
          Nx.to_list(
            apply(Axon.Activations, name, [Nx.tensor(z) | if(opts == [], do: [], else: [opts])])
          )

        options = Enum.map_join(opts, ", ", fn {k, v} -> "#{k}: #{v}" end)
        ~s({name: "#{name}", options: {#{options}}, out: #{inspect(out)}})
      end

    path = Path.join(dir, "activations.html")

    File.write!(path, """
    <body><script type="module">
    #{File.read!("lib/tycho/kino/network.js")}
    const z = #{inspect(z)}, wrong = [];
    for (const { name, options, out } of [#{Enum.join(wanted, ", ")}]) {
      const got = activate(name, z, options);
      if (!got.every((v, i) => Math.abs(v - out[i]) < 1e-5 * Math.max(1, Math.abs(out[i])))) wrong.push(`${name} ${JSON.stringify(options)}: ${got}`);
    }
    const pre = document.createElement("pre");
    pre.id = "tv-result";
    pre.textContent = JSON.stringify({ wrong });
    document.body.append(pre);
    </script></body>
    """)

    assert chrome(path)["wrong"] == []
  end

  test "the graph says the answers of the network, and what is not a number", %{tmp_dir: dir} do
    layer = fn k, b -> %{"kernel" => Nx.tensor(k), "bias" => Nx.tensor(b)} end
    input = Axon.input("x", shape: {nil, 1})
    one = Axon.dense(input, 1, activation: :sigmoid)
    two = Axon.dense(input, 2, activation: :softmax)
    number = Axon.dense(input, 1)
    x = Nx.tensor([[2.0], [-1.0]])

    widgets =
      for {kind, model, params, opts} <- [
            {:right, one, layer.([[1.0]], [0.0]), [labels: [1, 0], classes: ~w(no yes)]},
            {:wrong, one, layer.([[-1.0]], [0.0]), [labels: [1, 0], classes: ~w(no yes)]},
            {:softmax, two, layer.([[1.0, 0.0]], [0.0, 0.0]), [labels: [1, 1], classes: ~w(a b)]},
            {:number, number, layer.([[1.5]], [0.25]), [labels: [3.5, 1.5]]},
            {:nan, one, layer.([[:nan]], [0.0]), [labels: [1, 0]]},
            {:map, two, layer.([[1.0, :nan]], [0.0, 0.0]), [view: :map]}
          ] do
        opts = if opts[:view], do: opts, else: [inputs: x] ++ opts
        w = K.Graph.new(model, opts ++ [id: {:says, kind}, run: "says #{kind}"])
        {kind, w, params}
      end

    first = Map.new(widgets, fn {kind, w, _} -> {kind, connect(w, nil, 30_000)} end)

    for {kind, _, params} <- widgets do
      meta = %{run: "says #{kind}", type: :epoch, epoch: 0, params: %{"dense_0" => params}}
      Tycho.emit(%{}, meta)
    end

    events = collect(Map.new(widgets, fn {kind, w, _} -> {w.ref, kind} end))
    last = Map.new(widgets, fn {kind, w, _} -> {kind, connect(w, nil, 30_000)} end)
    for {kind, _, _} <- widgets, do: Tycho.stop({:says, kind})
    result = browse(dir, for({kind, w, _} <- widgets, do: {kind, w}), first, last, events)
    assert result["errors"] == [], Enum.join(result["errors"], "\n\n")

    for variant <- ~w(live last) do
      said = &result["widgets"]["#{&1}-#{variant}"]["content"]
      assert said.(:right) =~ "sample 1 of 2 · answer yes · right"
      assert said.(:right) =~ "epoch 1 "
      assert said.(:wrong) =~ "sample 1 of 2 · answer yes · wrong"
      assert said.(:softmax) =~ "sample 1 of 2 · answer b · wrong"
      assert said.(:number) =~ "sample 1 of 2 · target 3.5"
      refute said.(:number) =~ "Next mistake"
      assert said.(:nan) =~ "Some weights are NaN or infinite at this epoch"
      refute said.(:nan) =~ "right"
      assert said.(:map) =~ "not a number"
    end
  end

  test "the samples count epochs from 1, and say their scale, what was skipped and what is missing",
       %{tmp_dir: dir} do
    params = %{"d" => %{"k" => Nx.tensor(1.0)}}
    t = &Nx.tensor/1

    widgets = [
      rows:
        K.Samples.new(fn _ -> [{"a", t.([1, 2]), t.([1.0, 2.0])}, {"b", 2, "2"}] end,
          id: :rows,
          run: "samples"
        ),
      unit:
        K.Samples.new(fn _ -> Nx.iota({1, 2, 2}) |> Nx.divide(4) end, id: :unit, run: "samples"),
      own: K.Samples.new(fn _ -> Nx.iota({1, 2, 2}) |> Nx.add(3.0) end, id: :own, run: "samples"),
      slow: K.Samples.new(fn _ -> Process.sleep(300) end, id: :slow, run: "samples"),
      none: K.Samples.new(fn _ -> "x" end, id: :none, run: "none")
    ]

    first = Map.new(widgets, fn {kind, w} -> {kind, connect(w, nil, 30_000)} end)
    for e <- 0..2, do: Tycho.emit(%{}, %{run: "samples", type: :epoch, epoch: e, params: params})
    Tycho.emit(%{}, %{run: "none", type: :epoch, epoch: 0})
    events = collect(Map.new(widgets, fn {kind, w} -> {w.ref, kind} end))
    last = Map.new(widgets, fn {kind, w} -> {kind, connect(w, nil, 30_000)} end)
    for {kind, _} <- widgets, do: Tycho.stop(kind)
    result = browse(dir, widgets, first, last, events)
    assert result["errors"] == [], Enum.join(result["errors"], "\n\n")

    for variant <- ~w(live last) do
      said = &result["widgets"]["#{&1}-#{variant}"]["content"]
      assert said.(:rows) =~ "epoch 3"
      refute said.(:rows) =~ "epoch 0"
      assert said.(:rows) =~ "1 / 2 right"
      assert said.(:rows) =~ ~s(b 2 "2" ✗)
      assert said.(:unit) =~ "Black is 0 and white is 1, in every epoch."
      assert said.(:own) =~ "Each epoch is scaled to its own lowest value (black, here 3)"
      assert said.(:slow) =~ "1 epoch was skipped while samples were being made"
      assert said.(:none) =~ "This training sends no weights"
      refute said.(:none) =~ "waiting for training"
    end
  end

  test "the landscape counts epochs from 1 and says when a run trains twice at once",
       %{tmp_dir: dir} do
    model =
      Axon.input("x", shape: {nil, 2})
      |> Axon.dense(3, activation: :tanh)
      |> Axon.dense(1, activation: :sigmoid)

    {init, _} = Axon.build(model, seed: 0)
    start = init.(Nx.template({1, 2}, :f32), Axon.ModelState.empty()).data
    moved = fn s -> Nx.Defn.Composite.traverse(start, &Nx.add(&1, Nx.multiply(s, Nx.cos(&1)))) end
    x = Nx.tensor([[0.0, 1.0], [1.0, 0.0], [1.0, 1.0], [0.0, 0.0]])
    y = Nx.tensor([[1.0], [1.0], [0.0], [0.0]])

    widgets = [
      land: K.Landscape.new(model, x, y, loss: :binary_cross_entropy, resolution: 5, id: :land)
    ]

    first = Map.new(widgets, fn {kind, w} -> {kind, connect(w, nil, 30_000)} end)
    me = self()

    # Two trainings named the same, both alive: the second is left out.
    train = fn s, epochs ->
      spawn(fn ->
        Tycho.emit(%{}, %{type: :start, run: "same", epoch: 0, params: moved.(s)})

        for e <- epochs,
            do:
              Tycho.emit(%{}, %{
                type: :epoch,
                run: "same",
                epoch: e,
                params: moved.(s + 0.1 * (e + 1))
              })

        send(me, {:sent, self()})
        receive do: (:end -> Tycho.emit(%{}, %{type: :done, run: "same"}))
        send(me, {:ended, self()})
      end)
    end

    one = train.(0.0, 0..2)
    receive do: ({:sent, ^one} -> :ok)
    # Messages of two processes may arrive in any order: the widget has seen the first.
    Enum.find(1..200, fn _ ->
      entry = :sys.get_state(widgets[:land].pid).ctx.assigns.runs["same"]
      if entry != nil and length(entry.snaps) == 4, do: true, else: Process.sleep(10) && false
    end) || flunk("the widget never saw the first training")

    two = train.(3.0, 0..0)
    receive do: ({:sent, ^two} -> :ok)

    Enum.find(1..200, fn _ ->
      if MapSet.size(:sys.get_state(widgets[:land].pid).ctx.assigns.left) == 1,
        do: true,
        else: Process.sleep(10) && false
    end) || flunk("the widget never left the second training out")

    send(one, :end)
    receive do: ({:ended, ^one} -> :ok)
    send(two, :end)
    events = collect(Map.new(widgets, fn {kind, w} -> {w.ref, kind} end))
    last = Map.new(widgets, fn {kind, w} -> {kind, connect(w, nil, 30_000)} end)
    assert last.land.result != nil
    Tycho.stop(:land)
    result = browse(dir, widgets, first, last, events)
    assert result["errors"] == [], Enum.join(result["errors"], "\n\n")

    for variant <- ~w(live last) do
      said = result["widgets"]["land-#{variant}"]["content"]
      assert said =~ "up to epoch 3"
      assert said =~ "same trains twice at the same time, and the second is not shown"
    end
  end

  test "a training with no news for long is not said to be running", %{tmp_dir: dir} do
    w = K.Progress.new(id: :quiet_page, run: "q")
    Tycho.emit(%{}, %{type: :start, run: "q", epochs: 3})
    Tycho.emit(%{"loss" => 1.0}, %{type: :step, run: "q", epoch: 0, step: 1})
    now = connect(w, nil, 30_000)
    recorder = Tycho.record(Path.join(dir, "q.tycho"), run: "q", git: false)
    Tycho.emit(%{}, %{type: :start, run: "q", epochs: 3})
    # Written, before the file is made old.
    :sys.get_state(recorder)
    File.touch!(Path.join(dir, "q.tycho"), System.os_time(:second) - 7500)
    %Kino.Layout{items: [runs | _]} = K.Runs.new(dir, id: :quiet_runs)

    late = %{now | quiet: 200_000, patience: 30_000, elapsed: 260_000, eta: 60_000}

    part = fn id, module, payload ->
      %{id: id, title: id, module: module, payload: payload, events: []}
    end

    parts = [
      part.("late", w.module, late),
      part.("soon", w.module, %{late | quiet: 20_000}),
      part.("held", w.module, %{late | control: "pause", holding: true, quiet: nil}),
      part.("gone", w.module, %{late | control: "pause", holding: true}),
      part.("asked", w.module, %{late | control: "pause", quiet: 20_000}),
      part.("runs", runs.module, connect(runs, nil, 30_000))
    ]

    File.write!(Path.join(dir, "quiet.html"), Tycho.Report.page("quiet", nil, parts, test: true))
    result = chrome(Path.join(dir, "quiet.html"))
    assert result["errors"] == [], Enum.join(result["errors"], "\n\n")
    said = &result["widgets"][&1]["content"]

    assert said.("late") =~
             ~r/no news for 3:2\d.*\(an error, or early_stop.*elapsed 1:00 at the last event/s

    refute said.("late") =~ ~r/running|left/
    assert said.("soon") =~ ~r/running.*left ≈/s
    refute said.("soon") =~ "no news"
    assert said.("held") =~ "paused"
    assert said.("gone") =~ "no news for 3:2"
    refute said.("gone") =~ ~r/paused|left/
    assert said.("asked") =~ "pausing…"
    assert said.("runs") =~ "last written 2 h ago"

    for id <- [:quiet_page, :quiet_runs], do: Tycho.stop(id)
  end

  test "a training paused and stopped elsewhere, on open pages", %{tmp_dir: dir} do
    w = K.Progress.new(id: :paused_page, run: "p")
    h = K.Health.new(id: :paused_health, run: "p")
    first = %{progress: connect(w, nil, 30_000), health: connect(h, nil, 30_000)}
    Tycho.emit(%{}, %{type: :start, run: "p", epochs: 3})
    Tycho.emit(%{"loss" => 1.0}, %{type: :step, run: "p", epoch: 0, step: 1})
    Tycho.Control.request("p", :pause)
    # As the training says it when it looks.
    Tycho.emit(%{}, %{type: :change, change: :pause, run: "p", epoch: 0, step: 1})
    paused = collect(%{w.ref => :progress, h.ref => :health})
    now = %{progress: connect(w, nil, 30_000), health: connect(h, nil, 30_000)}
    result = browse(dir, [progress: w, health: h], first, now, paused)
    assert result["errors"] == [], Enum.join(result["errors"], "\n\n")
    said = fn result, key -> result["widgets"][key]["content"] end
    for v <- ~w(live last), do: assert(said.(result, "progress-#{v}") =~ ~r/paused.*Resume/s)

    # The clock goes on while it is paused, as the server's does; what is left waits. The
    # page is read after three seconds of it, not at once.
    payload = %{now.progress | elapsed: 60_000, eta: 60_000}
    part = %{id: "clock", title: "clock", module: w.module, payload: payload, events: []}
    page = Tycho.Report.page("clock", nil, [part], test: true)
    late = String.replace(page, "setTimeout(r, 500)", "setTimeout(r, 3500)")
    assert late != page
    File.write!(Path.join(dir, "clock.html"), late)
    clock = said.(chrome(Path.join(dir, "clock.html")), "clock")
    assert clock =~ ~r/elapsed 1:0[2-5] left ≈ 1:00/

    Tycho.emit(%{"loss" => 0.9}, %{type: :step, run: "p", epoch: 0, step: 2})
    Tycho.Control.request("p", :stop)
    asked = collect(%{w.ref => :progress, h.ref => :health})
    Tycho.emit(%{}, %{type: :done, run: "p", status: :halted})
    ended = collect(%{w.ref => :progress, h.ref => :health})
    last = %{progress: connect(w, nil, 30_000), health: connect(h, nil, 30_000)}
    events = Map.merge(asked, ended, fn _, a, b -> a ++ b end)
    result = browse(dir, [progress: w, health: h], now, last, events)
    assert List.last(asked.progress) |> elem(1) |> Map.get(:control) == "stop"
    assert said.(result, "progress-live") == said.(result, "progress-last")
    assert said.(result, "progress-last") =~ "stopped"
    assert said.(result, "health-live") == said.(result, "health-last")
    assert said.(result, "health-last") =~ "2 events checked"

    for id <- [:paused_page, :paused_health], do: Tycho.stop(id)
    Tycho.Control.reset("p")
  end

  # What was on its way when the page opened comes to it again, and in its first seconds every
  # event comes twice (Tycho.Kino.Assets.broadcast_event/3).
  test "a page opened in the middle of a training has each epoch once", %{tmp_dir: dir} do
    {x, _} = Nx.Random.uniform(Nx.Random.key(5), -1.0, 1.0, shape: {40, 2})
    y = Nx.greater(x[[.., 0]], 0) |> Nx.as_type(:s64)
    images = Nx.iota({6, 5, 5, 1}, type: :f32)

    model =
      Axon.input("x", shape: {nil, 2})
      |> Axon.dense(4, activation: :tanh)
      |> Axon.dense(2, activation: :softmax)

    line = Axon.input("x", shape: {nil, 2}) |> Axon.dense(1)

    conv =
      Axon.input("x", shape: {nil, 5, 5, 1})
      |> Axon.conv(2, kernel_size: 3)
      |> Axon.flatten()
      |> Axon.dense(2, activation: :softmax)

    copier = Axon.input("x", shape: {nil, 2}) |> Axon.dense(1) |> Axon.dense(2)
    inputs = %{line => {1, 2}, copier => {1, 2}, model => {1, 2}, conv => {1, 5, 5, 1}}
    o = &[id: {:midway, &1}, run: &1]

    widgets = [
      calibration: {K.Calibration.new(model, x, y, o.("calibration")), model},
      confusion: {K.Confusion.new(model, x, y, o.("confusion")), model},
      unnumbered: {K.Confusion.new(model, x, y, o.("unnumbered")), model},
      conv: {K.Conv.new(conv, images, o.("conv")), conv},
      decision: {K.Decision.new(model, x, y, o.("decision")), model},
      embeddings: {K.Embeddings.new(model, x, y, o.("embeddings")), model},
      examples: {K.Examples.new(model, x, y, o.("examples")), model},
      generations: {K.Generations.new(o.("generations")), nil},
      gradient_flow: {K.GradientFlow.new(model, o.("gradient_flow")), model},
      graph: {K.Graph.new(model, o.("graph")), model},
      histograms: {K.Histograms.new(model, o.("histograms")), model},
      regression: {K.Regression.new(line, x, x[[.., 0]], o.("regression")), line},
      forecast: {K.Forecast.new(line, x, x[[.., 0]], o.("forecast")), line},
      labels: {K.Labels.new(model, x, Nx.greater(x, 0.4), o.("labels")), model},
      anomaly: {K.Anomaly.new(copier, x, o.("anomaly")), copier},
      samples: {K.Samples.new(&Axon.predict(model, &1, x[0..1]), o.("samples")), model},
      slices: {K.Slices.new(model, x, y, [features: ["a", "b"]] ++ o.("slices")), model},
      threshold: {K.Threshold.new(model, x, y, [class: 1] ++ o.("threshold")), model}
    ]

    weights =
      Map.new(inputs, fn {model, shape} ->
        {init, _} = Axon.build(model, seed: 0)
        {model, init.(Nx.template(shape, :f32), Axon.ModelState.empty()).data}
      end)

    epochs = fn kind, model, epochs ->
      for e <- epochs do
        run = to_string(kind)

        if kind == :generations do
          fitness = [0.1 * e, 0.2, 0.5]
          Tycho.emit(%{}, %{type: :generation, run: run, generation: e, fitness: fitness})
        else
          params =
            Nx.Defn.Composite.traverse(weights[model], &Nx.add(&1, Nx.multiply(0.1 * e, &1)))

          meta = %{type: :epoch, run: run, params: params}
          meta = if kind == :unnumbered, do: meta, else: Map.put(meta, :epoch, e)
          Tycho.emit(%{"loss" => 1.0}, meta)
        end
      end
    end

    first =
      Map.new(widgets, fn {kind, {w, model}} ->
        if model,
          do: Tycho.emit(%{}, %{type: :start, run: to_string(kind), params: weights[model]})

        epochs.(kind, model, 0..2)
        # Taken in by now, and by some widgets not sent yet: they send every 200 ms.
        Process.sleep(100)
        flush(w.ref)
        {kind, connect(w, nil, 30_000)}
      end)

    for {kind, {_, model}} <- widgets, do: epochs.(kind, model, 3..5)
    widgets = for {kind, {w, _}} <- widgets, do: {kind, w}
    events = collect(Map.new(widgets, fn {kind, w} -> {w.ref, kind} end))
    last = Map.new(widgets, fn {kind, w} -> {kind, connect(w, nil, 30_000)} end)
    for {kind, _} <- widgets, do: Tycho.stop({:midway, to_string(kind)})

    result = browse(dir, widgets, first, last, events)
    assert result["errors"] == [], Enum.join(result["errors"], "\n\n")

    for {kind, _} <- widgets do
      [live, last] =
        for v <- ~w(live last), do: result["widgets"]["#{kind}-#{v}"]["content"]

      assert live == last, "#{kind}\n\nlive: #{live}\n\nlast: #{last}"
    end
  end

  test "the spike shown first is the last one whose batch was kept", %{tmp_dir: dir} do
    model = Axon.input("x", shape: {nil, 2}) |> Axon.dense(1, name: "out")
    {init, _} = Axon.build(model, seed: 0)
    state = init.(Nx.template({1, 2}, :f32), Axon.ModelState.empty())
    w = K.Flight.new(run: "kept", model: model, loss: :mean_squared_error, id: {:kept, :flight})
    first = %{kept: connect(w, nil, 30_000)}
    batch = {Nx.tensor([[1.0, 2.0], [3.0, 4.0]]), Nx.tensor([[1.0], [900.0]])}

    for k <- 1..3 do
      Tycho.emit(%{"loss" => 9.0 + k}, %{
        type: :spike,
        run: "kept",
        epoch: 0,
        step: 10 * k,
        median: 1.0,
        ratio: 9.0 + k,
        window: [1.0, 1.0, 1.0],
        flight: if(k < 3, do: %{index: k, batch: batch, model_state: state})
      })
    end

    Enum.find(1..500, fn _ ->
      a = :sys.get_state(w.pid).ctx.assigns
      if map_size(a.explained) == 3, do: true, else: Process.sleep(10) && false
    end) || flunk("the widget never took the spikes apart")

    events = collect(%{w.ref => :kept})
    last = %{kept: connect(w, nil, 30_000)}
    Tycho.stop({:kept, :flight})
    result = browse(dir, [kept: w], first, last, events)
    assert result["errors"] == [], Enum.join(result["errors"], "\n\n")

    for variant <- ~w(live last) do
      said = result["widgets"]["kept-#{variant}"]["content"]
      assert said =~ "Who carried the step"
      refute said =~ "No batch to take apart"
    end
  end

  test "a run has the color of its place among the runs, as in Compare", %{tmp_dir: dir} do
    model = Axon.input("x", shape: {nil, 2}) |> Axon.dense(1, activation: :sigmoid)
    {init, _} = Axon.build(model, seed: 0)
    start = init.(Nx.template({1, 2}, :f32), Axon.ModelState.empty()).data
    moved = fn s -> Nx.Defn.Composite.traverse(start, &Nx.add(&1, Nx.multiply(s, Nx.cos(&1)))) end
    x = Nx.tensor([[0.0, 1.0], [1.0, 0.0], [1.0, 1.0], [0.0, 0.0]])
    y = Nx.tensor([[1.0], [1.0], [0.0], [0.0]])
    loss = :binary_cross_entropy

    widgets = [
      land: K.Landscape.new(model, x, y, loss: loss, resolution: 5, id: :land_colors),
      sharp: K.Sharpness.new(model, x, y, loss: loss, directions: 2, id: :sharp_colors)
    ]

    first = Map.new(widgets, fn {kind, w} -> {kind, connect(w, nil, 30_000)} end)

    # Not in the order of the alphabet.
    for {run, s} <- [{"sgd", 0.0}, {"momentum", 1.0}, {"adam", 2.0}] do
      Tycho.emit(%{}, %{type: :start, run: run, epoch: 0, params: moved.(s)})

      for e <- 0..2,
          do: Tycho.emit(%{}, %{type: :epoch, run: run, epoch: e, params: moved.(s + 0.3 * e)})

      Tycho.emit(%{}, %{type: :done, run: run})
    end

    Enum.find(1..500, fn _ ->
      sharp = :sys.get_state(widgets[:sharp].pid).ctx.assigns
      land = :sys.get_state(widgets[:land].pid).ctx.assigns

      if length(sharp.results) == 3 and land.computing == nil and
           land.result != nil and length(land.result.runs) == 3,
         do: true,
         else: Process.sleep(10) && false
    end) || flunk("the widgets never measured the three runs")

    events = collect(Map.new(widgets, fn {kind, w} -> {w.ref, kind} end))
    last = Map.new(widgets, fn {kind, w} -> {kind, connect(w, nil, 30_000)} end)
    Enum.each([:land_colors, :sharp_colors], &Tycho.stop/1)
    result = browse(dir, widgets, first, last, events)
    assert result["errors"] == [], Enum.join(result["errors"], "\n\n")

    # Blue, orange and green, in the order the runs came.
    wanted = %{
      "sgd" => "rgb(37, 125, 224)",
      "momentum" => "rgb(244, 114, 48)",
      "adam" => "rgb(0, 184, 148)"
    }

    for kind <- ~w(land sharp), variant <- ~w(live last) do
      marks = result["widgets"]["#{kind}-#{variant}"]["marks"]
      assert Map.new(marks, fn [name, color] -> {hd(String.split(name)), color} end) == wanted
    end
  end

  test "sharpness counts epochs from 1, and says when a run trains twice at once or ends in NaN",
       %{tmp_dir: dir} do
    model =
      Axon.input("x", shape: {nil, 2})
      |> Axon.dense(3, activation: :tanh)
      |> Axon.dense(1, activation: :sigmoid)

    {init, _} = Axon.build(model, seed: 0)
    start = init.(Nx.template({1, 2}, :f32), Axon.ModelState.empty()).data
    moved = fn s -> Nx.Defn.Composite.traverse(start, &Nx.add(&1, Nx.multiply(s, Nx.cos(&1)))) end
    x = Nx.tensor([[0.0, 1.0], [1.0, 0.0], [1.0, 1.0], [0.0, 0.0]])
    y = Nx.tensor([[1.0], [1.0], [0.0], [0.0]])

    widgets = [
      sharp: K.Sharpness.new(model, x, y, loss: :binary_cross_entropy, directions: 3, id: :sharp)
    ]

    first = Map.new(widgets, fn {kind, w} -> {kind, connect(w, nil, 30_000)} end)
    me = self()

    train = fn run, s, epochs ->
      spawn(fn ->
        Tycho.emit(%{}, %{type: :start, run: run, epoch: 0, params: moved.(s)})

        for e <- epochs,
            do: Tycho.emit(%{}, %{type: :epoch, run: run, epoch: e, params: moved.(s + 0.1 * e)})

        send(me, {:sent, self()})
        receive do: (:end -> Tycho.emit(%{}, %{type: :done, run: run}))
        send(me, {:ended, self()})
      end)
    end

    one = train.("same", 0.0, 0..2)
    receive do: ({:sent, ^one} -> :ok)
    # Messages of two processes may arrive in any order: the widget has seen the first.
    Enum.find(1..200, fn _ ->
      entry = :sys.get_state(widgets[:sharp].pid).ctx.assigns.last["same"]
      if entry != nil and entry.epoch == 2, do: true, else: Process.sleep(10) && false
    end) || flunk("the widget never saw the first training")

    two = train.("same", 3.0, 0..0)
    receive do: ({:sent, ^two} -> :ok)

    Enum.find(1..200, fn _ ->
      if MapSet.size(:sys.get_state(widgets[:sharp].pid).ctx.assigns.left) == 1,
        do: true,
        else: Process.sleep(10) && false
    end) || flunk("the widget never left the second training out")

    send(one, :end)
    receive do: ({:ended, ^one} -> :ok)
    send(two, :end)
    receive do: ({:ended, ^two} -> :ok)

    nan = Nx.Defn.Composite.traverse(start, &Nx.multiply(&1, :nan))
    Tycho.emit(%{}, %{type: :start, run: "broken", epoch: 0, params: start})
    Tycho.emit(%{}, %{type: :epoch, run: "broken", epoch: 0, params: start})
    Tycho.emit(%{}, %{type: :epoch, run: "broken", epoch: 1, params: nan})
    Tycho.emit(%{}, %{type: :done, run: "broken"})

    Enum.find(1..500, fn _ ->
      a = :sys.get_state(widgets[:sharp].pid).ctx.assigns
      if a.error != nil and a.job == nil, do: true, else: Process.sleep(10) && false
    end) || flunk("the widget never measured")

    events = collect(Map.new(widgets, fn {kind, w} -> {w.ref, kind} end))
    last = Map.new(widgets, fn {kind, w} -> {kind, connect(w, nil, 30_000)} end)
    assert [%{run: "same", epoch: 2}] = last.sharp.results
    Tycho.stop(:sharp)
    result = browse(dir, widgets, first, last, events)
    assert result["errors"] == [], Enum.join(result["errors"], "\n\n")

    for variant <- ~w(live last) do
      said = result["widgets"]["sharp-#{variant}"]["content"]
      assert said =~ ~r/epoch.*same\s*3\s*[0-9]/s
      assert said =~ "same trains twice at the same time, and the second is not measured"
      assert said =~ "broken: the loss at its last weights (epoch 2) is not a number"
    end
  end

  test "the confusion matrix of one wrong in many, of a row of NaN, and of a class with no rows",
       %{tmp_dir: dir} do
    # Class 1 where the input is above a half, and class 0 elsewhere.
    fun = fn _params, x ->
      one = Nx.as_type(Nx.greater(x, 0.5), :f32)
      scores = Nx.concatenate([Nx.subtract(1, one), one, Nx.broadcast(-1, one)], axis: 1)
      Nx.add(scores, Nx.multiply(x, 0))
    end

    x = Nx.tensor([[1.0], [0.0] | List.duplicate([0.0], 399)])
    y = Nx.tensor([0 | List.duplicate(0, 400)])
    with_nan = Nx.tensor([[:nan], [0.0], [1.0], [1.0]])

    error = fn _params, x -> Nx.add(x, 0.5) end
    many = Nx.iota({5000, 1}, type: :f32)
    rare = Nx.tensor(for i <- 0..4999, do: if(i in 10..29, do: 1, else: 0))
    names = ["paid", "<fraud>"]

    widgets = [
      one:
        K.Confusion.new(fun, x, y, classes: ~w(a b <i>), samples: 401, id: :one, run: "matrix"),
      nan: K.Confusion.new(fun, with_nan, [0, 0, 1, 0], id: :nan, run: "matrix"),
      part: K.Confusion.new(fun, x, y, samples: 100, id: :part, run: "matrix"),
      # An error of each row, and 20 rows of a class that an even sample misses.
      error:
        K.Confusion.new(error, many, rare,
          samples: 100,
          classes: names,
          id: :error,
          run: "matrix"
        ),
      errors: K.Threshold.new(error, many, rare, classes: names, id: :errors, run: "matrix")
    ]

    first = Map.new(widgets, fn {kind, w} -> {kind, connect(w, nil, 30_000)} end)
    Tycho.emit(%{}, %{run: "matrix", type: :epoch, epoch: 0, params: %{}})
    events = collect(Map.new(widgets, fn {kind, w} -> {w.ref, kind} end))
    last = Map.new(widgets, fn {kind, w} -> {kind, connect(w, nil, 30_000)} end)
    for {kind, _} <- widgets, do: Tycho.stop(kind)
    result = browse(dir, widgets, first, last, events)
    assert result["errors"] == [], Enum.join(result["errors"], "\n\n")

    for variant <- ~w(live last) do
      said = &result["widgets"]["#{&1}-#{variant}"]["content"]
      assert said.(:one) =~ "epoch 1 "
      assert said.(:one) =~ "accuracy 99.8% (400/401)"
      # Neither 100% nor 0%, and nothing said of the classes with no rows.
      assert said.(:one) =~ ~r/a\s*400\s*>99%\s*1\s*<1%\s*0\s*0%/
      assert said.(:one) =~ ~r/<i>\s*0\s*-\s*0\s*-\s*0\s*-/
      assert said.(:one) =~ ~r/<i>\s*-\s*-\s*-\s*0/
      refute said.(:one) =~ "evenly spaced"
      assert said.(:nan) =~ "1 of the 4 rows is left out: the model gives NaN for it"
      assert said.(:nan) =~ "accuracy 66.7% (2/3)"
      assert said.(:part) =~ "Over 100 of the 401 rows, evenly spaced"
      refute said.(:part) =~ "scores"
      assert said.(:error) =~ "Among them there are none of the 20 <fraud>. samples: 5000"

      for kind <- [:error, :errors] do
        assert said.(kind) =~ "These look like scores, not probabilities. One number a row"
      end
    end
  end

  test "the decision map of names with markup, of weights that became NaN, and of ten classes",
       %{tmp_dir: dir} do
    line = Axon.input("x", shape: {nil, 2}) |> Axon.dense(1, activation: :sigmoid)
    ten = Axon.input("x", shape: {nil, 30}) |> Axon.dense(10, activation: :softmax)
    x = Nx.tensor([[-1.0, 0.0], [-2.0, 1.0], [1.0, 0.5], [2.0, -1.0]])
    layer = &%{"dense_0" => %{"kernel" => Nx.tensor(&1), "bias" => Nx.tensor(&2)}}

    widgets = [
      names:
        K.Decision.new(line, x, Nx.tensor([0, 0, 1, 0]),
          classes: ["<i>no</i>", "yes"],
          id: :names,
          run: "map"
        ),
      ten:
        K.Decision.new(ten, Nx.iota({200, 30}, type: :f32), Nx.remainder(Nx.iota({200}), 10),
          samples: 100,
          id: :ten,
          run: "ten"
        )
    ]

    first = Map.new(widgets, fn {kind, w} -> {kind, connect(w, nil, 30_000)} end)
    emit = &Tycho.emit(%{}, %{run: &1, type: :epoch, epoch: &2, params: &3})
    emit.("map", 0, layer.([[1.0], [0.0]], [0.0]))
    emit.("ten", 0, layer.(List.duplicate(List.duplicate(0.1, 10), 30), List.duplicate(0.0, 10)))
    events = collect(Map.new(widgets, fn {kind, w} -> {w.ref, kind} end))
    last = Map.new(widgets, fn {kind, w} -> {kind, connect(w, nil, 30_000)} end)
    result = browse(dir, widgets, first, last, events)
    assert result["errors"] == [], Enum.join(result["errors"], "\n\n")

    for variant <- ~w(live last) do
      said = &result["widgets"]["#{&1}-#{variant}"]["content"]
      assert said.(:names) =~ "epoch 1"
      assert said.(:names) =~ "accuracy on samples 75.0% (3/4)"
      assert said.(:names) =~ "<i>no</i>"
      assert said.(:ten) =~ "100 of the 200 rows are drawn, evenly spaced"
      assert said.(:ten) =~ "From the ninth class on the colors come back"
    end

    # Weights at NaN are no class.
    emit.("map", 1, layer.([[:nan], [0.0]], [0.0]))
    events = collect(Map.new(widgets, fn {kind, w} -> {w.ref, kind} end))
    last = Map.new(widgets, fn {kind, w} -> {kind, connect(w, nil, 30_000)} end)
    for {kind, _} <- widgets, do: Tycho.stop(kind)
    result = browse(dir, widgets, first, last, events)
    assert result["errors"] == [], Enum.join(result["errors"], "\n\n")

    for variant <- ~w(live last) do
      said = result["widgets"]["names-#{variant}"]["content"]
      assert said =~ "epoch 2"
      assert said =~ "gives NaN everywhere at this epoch"
      refute said =~ "accuracy on samples"
    end
  end

  test "the curves of a page opened during the training, and of one opened after it",
       %{tmp_dir: dir} do
    id = &{:browser_lines, &1}

    widgets = [
      curves: K.Curves.new(id: id.(:curves), run: "a <b>", smoothing: 0.5),
      by_epoch: K.Curves.new(id: id.(:by_epoch), run: "loop"),
      compare: K.Compare.new(id: id.(:compare)),
      thinned: K.Compare.new(id: id.(:thinned), metrics: ["loss"], window: 30, by: :epoch),
      other: K.Compare.new(id: id.(:other), metrics: ["bleu"], by: :time),
      waiting: K.Curves.new(id: id.(:waiting), run: "never")
    ]

    epoch = fn run, e, more ->
      meta = %{run: run, epoch: e, hyperparams: %{lr: 0.01, seed: 1, name: run}}

      for s <- 1..10 do
        meta = Map.merge(meta, %{type: :step, step: 10 * e + s})
        Tycho.emit(%{"loss" => 1 / (10 * e + s), "accuracy" => 0.5}, meta)
      end

      numbers = Map.merge(%{"validation_loss" => 1 + abs(e - 1) / 10}, more)
      Tycho.emit(numbers, Map.merge(meta, %{type: :epoch, step: 10 * e + 10}))
    end

    Tycho.emit(%{}, %{type: :start, run: "a <b>", epochs: 4})
    epoch.("a <b>", 0, %{})
    # In the middle of it, with some of it not told yet to the pages already open.
    first = Map.new(widgets, fn {kind, w} -> {kind, connect(w, nil, 30_000)} end)
    epoch.("a <b>", 1, %{})
    change = %{type: :change, change: :learning_rate, value: 0.001, previous: 0.01}
    Tycho.emit(%{}, Map.merge(change, %{run: "a <b>", epoch: 2, step: 21}))
    epoch.("a <b>", 2, %{})
    Process.sleep(150)
    epoch.("a <b>", 3, %{"validation_accuracy" => :nan})
    Tycho.emit(%{}, %{type: :done, run: "a <b>", status: :halted})

    train = fn s, _ -> {s, %{"loss" => 0.25, "validation_loss" => 0.5}} end
    Tycho.Loop.run(Tycho.Loop.new(train, 0, run: "loop", epochs: 2))

    events = collect(Map.new(widgets, fn {kind, w} -> {w.ref, kind} end))
    last = Map.new(widgets, fn {kind, w} -> {kind, connect(w, nil, 30_000)} end)
    for {kind, _} <- widgets, do: Tycho.stop(id.(kind))
    result = browse(dir, widgets, first, last, events)
    assert result["errors"] == [], Enum.join(result["errors"], "\n\n")

    said = fn kind, variant -> result["widgets"]["#{kind}-#{variant}"]["content"] end
    drawn = fn kind, variant -> result["widgets"]["#{kind}-#{variant}"]["drawn"] end

    for {kind, _} <- widgets do
      assert said.(kind, "live") == said.(kind, "last")
      # The points too, those that came while the page was opening included.
      assert {kind, drawn.(kind, "live")} == {kind, drawn.(kind, "last")}
    end

    assert [_, _ | _] = drawn.(:curves, "last")

    curves = said.(:curves, "last")
    assert curves =~ "a <b> · epoch 4 · stopped"
    assert curves =~ "best: epoch 2 (1.0) · 2 epochs without improving"
    assert curves =~ "step 21: learning rate 0.01 → 0.001"
    assert curves =~ "validation NaN"
    assert said.(:by_epoch, "last") =~ ~r/loop · epoch 2 · done.*validation 0.5/s

    compare = said.(:compare, "last")
    assert compare =~ ~r/run\s*lr\s*name\s*seed\s*epochs\s*loss \(last\)\s*loss \(best\)/
    # Its loss came by step only, and the other's by epoch: the lowest step is not its best.
    assert compare =~ ~r/a <b> stopped\s*0.01\s*a <b>\s*1\s*4\s*0.025\s*-\s*1.2\s*1/
    assert compare =~ ~r/loop\s*-\s*-\s*-\s*2\s*0.25\s*0.25\s*0.5\s*0.5/
    assert compare =~ "a <b>, step 21: learning rate 0.01 → 0.001"
    assert said.(:thinned, "last") =~ "a <b>, epoch 3: learning rate 0.01 → 0.001"
    assert said.(:other, "last") =~ ~s|metrics: ["accuracy", "loss"]|
    assert said.(:waiting, "last") =~ "Waiting for a training to start"
  end

  test "Compare puts in bold the best of the epochs, and never that of a step", %{tmp_dir: dir} do
    widgets = [
      ended: K.Compare.new(id: :bold_ended, metrics: ["loss"], runs: ["small", "large", "new"]),
      steps: K.Compare.new(id: :bold_steps, metrics: ["loss"], runs: ["x", "y"])
    ]

    first = Map.new(widgets, fn {kind, w} -> {kind, connect(w, nil, 30_000)} end)

    steps = fn run, losses ->
      for {loss, i} <- Enum.with_index(losses, 1),
          do: Tycho.emit(%{"loss" => loss}, %{type: :step, run: run, epoch: 0, step: i})
    end

    for {run, losses, mean} <- [
          {"small", [0.9, 0.1, 0.25], 0.65},
          {"large", [0.6, 0.5, 0.55], 0.55}
        ] do
      steps.(run, losses)
      Tycho.emit(%{"loss" => mean}, %{type: :epoch, run: run, epoch: 0, step: 3})
    end

    # In its first epoch, with the lowest loss of all.
    steps.("new", [0.7, 0.02])
    # And two that give the loss by step only.
    steps.("x", [0.9, 0.3])
    steps.("y", [0.8, 0.4])

    events = collect(Map.new(widgets, fn {kind, w} -> {w.ref, kind} end))
    last = Map.new(widgets, fn {kind, w} -> {kind, connect(w, nil, 30_000)} end)
    for id <- [:bold_ended, :bold_steps], do: Tycho.stop(id)
    result = browse(dir, widgets, first, last, events)
    assert result["errors"] == [], Enum.join(result["errors"], "\n\n")

    for variant <- ~w(live last) do
      ended = result["widgets"]["ended-#{variant}"]
      assert ended["best"] == ["0.55", "0.55"]
      assert ended["content"] =~ ~r/small 1 0.65 0.65 large 1 0.55 0.55 new 0 0.02 -/
      steps = result["widgets"]["steps-#{variant}"]
      assert steps["best"] == []
      assert steps["content"] =~ ~r/loss \(last\) loss \(lowest step\) x 0 0.3 0.3 y 0 0.4 0.4/
    end
  end

  test "a loss that can no longer be read is below a limit, wherever it was", %{tmp_dir: dir} do
    path = Path.join(dir, "unread.tycho")
    Tycho.record(path, run: "lost", params: false)

    widgets = [
      progress: K.Progress.new(id: :unread_progress, run: "lost"),
      curves: K.Curves.new(id: :unread_curves, run: "lost"),
      compare: K.Compare.new(id: :unread_compare, metrics: ["loss"], runs: ["fine", "lost"])
    ]

    first = Map.new(widgets, fn {kind, w} -> {kind, connect(w, nil, 30_000)} end)

    for {run, epochs} <- [
          {"fine", [{0.9, nil}, {0.7, nil}]},
          {"lost", [{5.0e6, nil}, {nil, 13.0}]}
        ] do
      Tycho.emit(%{}, %{type: :start, run: run, epochs: 2})

      for {{loss, limit}, e} <- Enum.with_index(epochs) do
        metrics = if loss, do: %{"loss" => loss}, else: %{}
        meta = %{type: :epoch, run: run, epoch: e, step: 10 * (e + 1)}
        meta = if limit, do: Map.put(meta, :unread, %{"loss" => limit}), else: meta
        Tycho.emit(Map.put(metrics, "validation_loss", 0.5 - e / 10), meta)
      end

      Tycho.emit(%{}, %{type: :done, run: run, status: :completed, epoch: 1})
    end

    events = collect(Map.new(widgets, fn {kind, w} -> {w.ref, kind} end))
    last = Map.new(widgets, fn {kind, w} -> {kind, connect(w, nil, 30_000)} end)
    for id <- [:unread_progress, :unread_curves, :unread_compare], do: Tycho.stop(id)
    result = browse(dir, widgets, first, last, events)
    assert result["errors"] == [], Enum.join(result["errors"], "\n\n")

    for variant <- ~w(live last) do
      says = fn kind -> result["widgets"]["#{kind}-#{variant}"]["content"] end
      assert says.("progress") =~ "loss < 13.0000 val loss 0.4000"
      assert says.("curves") =~ "loss < 13 validation 0.4"
      # Its last loss and no best, next to one whose loss was read all along.
      assert says.("compare") =~ ~r/fine 2 0.7 0.7 0.4 0.4 lost 2 < 13 - 0.4 0.4/

      assert result["widgets"]["compare-#{variant}"]["best"] == [
               "0.7",
               "0.7",
               "0.4",
               "0.4",
               "0.4",
               "0.4"
             ]
    end

    file = Path.join(dir, "unread.html")
    html = Tycho.Report.html(path, analyses: [])
    File.write!(file, String.replace(html, "<body>", ~s(<body data-test="true">), global: false))
    result = chrome(file)
    assert result["errors"] == [], Enum.join(result["errors"], "\n\n")
    assert result["widgets"]["report"]["content"] =~ ~r/loss < 13\.0\d* - validation_loss 0\.4/
  end

  test "the group a finding says got worse has its line, not being among the worst",
       %{tmp_dir: dir} do
    w = K.Slices.new(id: :told, run: "told", discover: false)
    first = %{slices: connect(w, nil, 30_000)}
    y = for i <- 0..999, do: rem(i, 10)
    # Class 9 goes from 20% wrong to 48%; the others from 90% to 50%, or 5% for class 8.
    now =
      &case &1 do
        9 -> 48
        8 -> 5
        _ -> 50
      end

    for e <- 0..9 do
      wrong = &if(e < 5, do: if(&1 == 9, do: 20, else: 90), else: now.(&1))

      said =
        for {c, i} <- Enum.with_index(y),
            do: if(div(i, 10) < wrong.(c), do: rem(c + 1, 10), else: c)

      sure = Nx.equal(Nx.new_axis(Nx.tensor(said), 1), Nx.iota({1, 10}))
      probs = Nx.add(Nx.multiply(sure, 0.9), 0.01)
      Tycho.Predictions.emit(probs, y, run: "told", epoch: e)
      Tycho.emit(%{"loss" => 1.0}, %{type: :epoch, run: "told", epoch: e})
    end

    events = collect(%{w.ref => :slices})
    last = %{slices: connect(w, nil, 30_000)}
    Tycho.stop(:told)
    result = browse(dir, [slices: w], first, last, events)
    assert result["errors"] == [], Enum.join(result["errors"], "\n\n")

    for variant <- ~w(live last) do
      said = result["widgets"]["slices-#{variant}"]["content"]
      assert said =~ "class 9 got worse while the average improved"
      assert said =~ "went from 20.0% (epochs 1 to 3) to 48.0% (the last 3)"
      assert said =~ "by epoch (the 7 worst, and class 9)"
      assert said =~ ~r/class 6\s+■ class 9\s+┅ average/
    end
  end

  test "of many classes: the groups a finding names come first, and the likeliest of an answer",
       %{tmp_dir: dir} do
    # Class 0 is wrong in 45 of 60, the first 40 classes in their only row, the others never.
    names = for i <- 0..79, do: if(i == 0, do: ",", else: "k#{i}")
    y = List.duplicate(0, 60) ++ Enum.to_list(1..40) ++ for(i <- 0..599, do: 41 + rem(i, 39))

    said =
      for {c, i} <- Enum.with_index(y),
          do: if((c == 0 and i < 45) or c in 1..40, do: 41, else: c)

    sure = Nx.equal(Nx.new_axis(Nx.tensor(said), 1), Nx.iota({1, 80}))
    probs = Nx.divide(Nx.add(sure, 0.001), 1.08)

    # It answers the softmax of its input.
    same = %{"same" => %{"kernel" => Nx.eye(80, type: :f32)}}
    input = Axon.input("x", shape: {nil, 80})
    model = Axon.dense(input, 80, name: "same", use_bias: false, activation: :softmax)
    x = Nx.tensor([for(i <- 0..79, do: if(i == 70, do: 3.0, else: i / 100))])

    widgets = [
      slices: K.Slices.new(id: :many, run: "many", discover: false, classes: names),
      why:
        K.Attribution.new(model, x,
          id: :many_why,
          run: "many",
          y: Nx.tensor([5]),
          classes: names
        )
    ]

    first = Map.new(widgets, fn {k, w} -> {k, connect(w, nil, 30_000)} end)

    for e <- 0..1 do
      Tycho.Predictions.emit(probs, y, run: "many", epoch: e)
      meta = %{type: :epoch, run: "many", epoch: e, params: same}
      Tycho.emit(%{"loss" => 1.0}, meta)
    end

    events = collect(Map.new(widgets, fn {k, w} -> {w.ref, k} end))
    last = Map.new(widgets, fn {k, w} -> {k, connect(w, nil, 30_000)} end)
    result = browse(dir, widgets, first, last, events)
    Tycho.stop(:many)
    Tycho.stop(:many_why)
    assert result["errors"] == [], Enum.join(result["errors"], "\n\n")

    for variant <- ~w(live last) do
      slices = result["widgets"]["slices-#{variant}"]["content"]
      assert slices =~ "Served worst by class: “,”"
      assert slices =~ "the worst are told by what is sure: 1 wrong of 1 says less than 60 of 80"
      # In the chart by epoch, the first of the worst.
      assert slices =~ ~r/by epoch \(the 8 worst\).*?■ ,\s+■ k1\s/s

      why = result["widgets"]["why-#{variant}"]["content"]
      assert why =~ "the likeliest; the other 67 classes have"
      # The true class is there, though not among the likeliest.
      assert why =~ ~r/true class: k5.*k70\s+\d+%\s+k79\s+2%.*k5\s+1%/s
      refute why =~ ~r/k6\s+1%/
    end
  end

  test "the predictions a training sends: open pages wait for them, and start again with others",
       %{tmp_dir: dir} do
    data = fn n, classes ->
      {x, _} = Nx.Random.normal(Nx.Random.key(n), shape: {n, 3})
      y = x[[.., 0]] |> Nx.greater(0) |> Nx.as_type(:s64)
      sharp = Nx.multiply(x[[.., 0..0]], Nx.iota({1, classes}))
      {x, y, &(sharp |> Nx.multiply(&1 + 1) |> Axon.Activations.softmax())}
    end

    names = [features: ["age", "a <b>", "c"]]

    widgets = [
      confusion: K.Confusion.new([id: {:sent, :confusion}, run: "sent"] ++ names),
      calibration: K.Calibration.new(id: {:sent, :calibration}, run: "sent"),
      threshold: K.Threshold.new(id: {:sent, :threshold}, run: "sent"),
      slices: K.Slices.new([id: {:sent, :slices}, run: "sent"] ++ names),
      regression: K.Regression.new([id: {:sent, :regression}, run: "numbers"] ++ names),
      examples: K.Examples.new(id: {:sent, :examples}, run: "sent"),
      labels:
        K.Labels.new(id: {:sent, :labels}, run: "several", labels: ["<b>dog</b>", "car", "tree"]),
      anomaly: K.Anomaly.new(id: {:sent, :anomaly}, run: "copies"),
      never: K.Confusion.new(id: {:sent, :never}, run: "numbers")
    ]

    train = fn {x, y, said}, epochs ->
      runs = ["sent", "numbers", "several", "copies"]
      for run <- runs, do: Tycho.emit(%{}, %{type: :start, run: run})

      for e <- 0..(epochs - 1) do
        inputs = if e == 0, do: x
        o = &[run: &1, epoch: e, inputs: inputs]
        Tycho.Predictions.emit(said.(e), y, o.("sent"))
        near = Nx.multiply(x[[.., 0]], 1 - 0.5 / (e + 1))
        Tycho.Predictions.emit(near, x[[.., 0]], [task: :regression] ++ o.("numbers"))
        several = x |> Nx.multiply(e + 1) |> Axon.Activations.sigmoid()
        Tycho.Predictions.emit(several, Nx.greater(x, 0.4), [task: :labels] ++ o.("several"))
        copied = [task: :copies, run: "copies", epoch: e, features: ["<b>a</b>", "b", "c"]]
        odd = for i <- 0..(Nx.axis_size(x, 0) - 1), do: if(i < 6, do: 1, else: 0)
        Tycho.Predictions.emit(Nx.multiply(x, 0.3 * (e + 1)), x, [anomalies: odd] ++ copied)

        for run <- runs, do: Tycho.emit(%{"loss" => 1.0}, %{type: :epoch, run: run, epoch: e})

        Process.sleep(300)
      end

      for run <- runs, do: Tycho.emit(%{}, %{type: :done, run: run})
    end

    kinds = Map.new(widgets, fn {kind, w} -> {w.ref, kind} end)

    for {name, trainings} <- [
          waiting: [{data.(80, 2), 3}],
          again: [{data.(90, 2), 1}, {data.(70, 2), 2}]
        ] do
      first = Map.new(widgets, fn {kind, w} -> {kind, connect(w, nil, 30_000)} end)
      flush()
      for {rows, epochs} <- trainings, do: train.(rows, epochs)
      events = collect(kinds)
      last = Map.new(widgets, fn {kind, w} -> {kind, connect(w, nil, 30_000)} end)
      result = browse(dir, widgets, first, last, events)
      assert result["errors"] == [], Enum.join(result["errors"], "\n\n")
      said = &result["widgets"]["#{&1}-#{&2}"]["content"]

      for {kind, _} <- widgets,
          do: assert(said.(kind, "live") == said.(kind, "last"), "#{name}, #{kind}")

      n = trainings |> List.last() |> elem(0) |> elem(0) |> Nx.axis_size(0)
      assert said.(:confusion, "live") =~ "/#{n})"
      assert said.(:calibration, "live") =~ "#{n} examples"
      assert said.(:threshold, "live") =~ "of #{n} examples"
      assert said.(:slices, "live") =~ "#{n} examples"
      assert said.(:regression, "live") =~ "#{n} examples"
      assert said.(:examples, "live") =~ "#{n} examples followed"
      assert said.(:labels, "live") =~ ~r/3 labels, #{n} rows.*<b>dog<.b>/s
      assert said.(:anomaly, "live") =~ ~r/#{n} rows, 6 anomalies.*<b>a<.b>/s
      assert said.(:never, "live") =~ "these are numbers (values=)"
    end

    for {kind, _} <- widgets, do: Tycho.stop({:sent, kind})
  end

  test "a class learned late is not one never learned, and an order that says nothing is said so",
       %{tmp_dir: dir} do
    widgets = [
      examples: K.Examples.new(id: {:late, :examples}, run: "late"),
      threshold: K.Threshold.new(id: {:late, :threshold}, run: "luck"),
      top: K.Threshold.new(id: {:late, :top}, run: "top"),
      nearly: K.Threshold.new(id: {:late, :nearly}, run: "nearly"),
      back: K.Threshold.new(id: {:late, :back}, run: "back")
    ]

    first = Map.new(widgets, fn {kind, w} -> {kind, connect(w, nil, 30_000)} end)
    # Class 2 is wrong for eight epochs and right in the last two; class 1 always wrong;
    # and three rows of class 0 are of class 1, by what the model says.
    y = for i <- 0..199, do: if(i < 20, do: 2, else: if(i < 40, do: 1, else: 0))
    lucky = Nx.tensor(for i <- 0..199, do: rem(i * 37, 200) / 200)
    # Right about its surest ones and wrong about its least sure: the AUC of chance.
    top = for i <- 0..999, do: if(i < 40 or i >= 960, do: 1, else: 0)
    ranks = Nx.tensor(for i <- 0..999, do: 0.999 - i / 1002)
    # The rows of the class have the lowest probabilities of it.
    back = Nx.tensor(for i <- 0..199, do: (i + 1) / 202)
    # 999 of 1000 found, and one false alarm.
    many = for i <- 0..1999, do: if(i < 1000, do: 1, else: 0)
    nearly = Nx.tensor(for i <- 0..1999, do: if(i < 999 or i == 1500, do: 0.9, else: 0.1))

    for e <- 0..9 do
      said =
        for {c, i} <- Enum.with_index(y) do
          cond do
            i > 196 -> 1
            c == 1 or (c == 2 and e < 8) -> 0
            true -> c
          end
        end

      sure = Nx.equal(Nx.new_axis(Nx.tensor(said), 1), Nx.iota({1, 3}))
      probs = Nx.add(Nx.multiply(sure, 0.7), 0.1)
      Tycho.Predictions.emit(probs, y, run: "late", epoch: e)
      Tycho.Predictions.emit(lucky, Enum.map(y, &min(&1, 1)), run: "luck", epoch: e)
      Tycho.Predictions.emit(back, Enum.map(y, &min(&1, 1)), run: "back", epoch: e)

      Tycho.Predictions.emit(ranks, top, run: "top", epoch: e)
      Tycho.Predictions.emit(nearly, many, run: "nearly", epoch: e)

      for run <- ~w(late luck top nearly back),
          do: Tycho.emit(%{"loss" => 1.0}, %{type: :epoch, run: run, epoch: e})
    end

    events = collect(Map.new(widgets, fn {kind, w} -> {w.ref, kind} end))
    last = Map.new(widgets, fn {kind, w} -> {kind, connect(w, nil, 30_000)} end)
    for {kind, _} <- widgets, do: Tycho.stop({:late, kind})
    result = browse(dir, widgets, first, last, events)
    assert result["errors"] == [], Enum.join(result["errors"], "\n\n")

    for variant <- ~w(live last) do
      said = &result["widgets"]["#{&1}-#{variant}"]["content"]
      assert said.(:examples) =~ "Not counted here: 1, where the model prefers another"
      assert said.(:examples) =~ "Not counted here: 2, learned late"
      assert said.(:threshold) =~ "cannot be told from chance"
      assert said.(:threshold) =~ "may be luck"
      assert said.(:top) =~ "cannot be told from chance"
      assert said.(:top) =~ "some of the thresholds get far more"
      refute said.(:top) =~ "be luck"
      assert said.(:back) =~ "in the opposite order" and not (said.(:back) =~ "be luck")
      assert said.(:nearly) =~ "999 of the 1,000"
      assert said.(:nearly) =~ "99.9% are right"
      refute said.(:nearly) =~ "(100%"
    end
  end

  # The page, in Chrome, as many times as needed: the widgets that ask their server for
  # something when they open (the maps of an example, a projection's history) are
  # answered here, by the widget's own server, and the page is loaded again with the
  # answers delivered after the other events, as Livebook would.
  defp browse(dir, widgets, first, last, events, answers \\ %{}, asked \\ MapSet.new(), pass \\ 1) do
    page =
      Tycho.Report.page(
        "widgets",
        nil,
        Enum.flat_map(widgets, fn {kind, w} ->
          for {variant, payload, sent} <- [
                {"live", first[kind], Map.get(events, kind, [])},
                {"last", last[kind], []}
              ] do
            key = "#{kind}-#{variant}"

            %{
              id: key,
              title: "#{kind} (#{variant})",
              module: w.module,
              payload: payload,
              events: sent ++ Map.get(answers, key, [])
            }
          end
        end),
        test: true
      )

    path = Path.join(dir, "widgets.html")
    File.write!(path, page)
    result = chrome(path)

    new =
      for {key, w} <- result["widgets"],
          request <- w["pushed"],
          not MapSet.member?(asked, {key, request}),
          do: {key, request}

    if new == [] or pass == 4 do
      result
    else
      by_key = Map.new(widgets, fn {kind, w} -> {Atom.to_string(kind), w} end)

      answers =
        Enum.reduce(new, answers, fn {key, [event, payload]}, answers ->
          widget = by_key[key |> String.split("-") |> Enum.drop(-1) |> Enum.join("-")]
          send(widget.pid, {:event, event, payload, %{origin: inspect(self())}})
          replies = Map.get(collect(%{widget.ref => key}), key, [])
          Map.update(answers, key, replies, &(&1 ++ replies))
        end)

      asked = Enum.reduce(new, asked, &MapSet.put(&2, &1))
      browse(dir, widgets, first, last, events, answers, asked, pass + 1)
    end
  end

  defp caught_up(widget, epoch, tries \\ 500) do
    case List.first(:sys.get_state(widget.pid).ctx.assigns.columns) do
      %{epoch: ^epoch} ->
        :ok

      other ->
        if tries == 0, do: flunk("the widget stopped at #{inspect(other)}")
        Process.sleep(5)
        caught_up(widget, epoch, tries - 1)
    end
  end

  defp flush(ref) do
    receive do
      {:runtime_broadcast, _, ^ref, _} -> flush(ref)
    after
      0 -> :ok
    end
  end

  defp flush do
    receive do
      {:runtime_broadcast, _, _, _} -> flush()
      {:event, _, _, _} -> flush()
    after
      0 -> :ok
    end
  end

  defp checked(widget, tries \\ 1_200) do
    if match?(%{status: "checking"}, connect(widget, nil, 30_000)) do
      assert tries > 0, "a check of data did not end"
      Process.sleep(50)
      checked(widget, tries - 1)
    end
  end

  # The events each widget sent, until none has sent one for a while (some compute in
  # the background: the landscape, the projections, the samples).
  defp collect(kinds, acc \\ %{}, deadline \\ System.monotonic_time(:millisecond) + 120_000) do
    receive do
      message when elem(message, 0) in [:runtime_broadcast, :event] ->
        {ref, event, payload} =
          case message do
            {:runtime_broadcast, "js_live", ref, {:event, event, payload, _}} ->
              {ref, event, payload}

            {:event, event, payload, %{ref: ref}} ->
              {ref, event, payload}
          end

        acc =
          case kinds[ref] do
            nil -> acc
            kind -> Map.update(acc, kind, [{event, payload}], &[{event, payload} | &1])
          end

        if System.monotonic_time(:millisecond) > deadline,
          do: reverse(acc),
          else: collect(kinds, acc, deadline)
    after
      1_500 -> reverse(acc)
    end
  end

  defp reverse(acc), do: Map.new(acc, fn {k, v} -> {k, Enum.reverse(v)} end)

  defp chrome(path) do
    chrome = Application.fetch_env!(:tycho, :chrome)

    # Chrome's own log lines (GPU, display) go to stderr: out of the test output.
    {out, 0} =
      System.cmd(
        "sh",
        [
          "-c",
          ~s(exec "$0" "$@" 2>/dev/null),
          chrome,
          "--headless=new",
          "--disable-gpu",
          "--no-sandbox",
          "--no-first-run",
          "--window-size=1200,900",
          "--virtual-time-budget=60000",
          "--dump-dom",
          "file://" <> Path.expand(path)
        ]
      )

    case Regex.run(~r{<pre id="tv-result">(.*?)</pre>}s, out) do
      [_, json] -> json |> unescape() |> decode()
      nil -> flunk("the page never finished:\n" <> String.slice(out, -2000, 2000))
    end
  end

  defp unescape(html) do
    html
    |> String.replace("&lt;", "<")
    |> String.replace("&gt;", ">")
    |> String.replace("&quot;", "\"")
    |> String.replace("&amp;", "&")
  end

  # The result is small and plain: Erlang's json (OTP 27+), or Elixir's JSON.
  defp decode(json) do
    cond do
      # null as nil, as Livebook gives it to the widgets.
      Code.ensure_loaded?(:json) -> json |> :json.decode(:ok, %{null: nil}) |> elem(0)
      Code.ensure_loaded?(JSON) -> apply(JSON, :decode!, [json])
    end
  end

  # A training that branched after epoch 1, as the Python package sends it: three pairs
  # of branches, the treatment lower by about 0.05, the placebo spread by chance.
  defp flight_events do
    example = fn row, loss, share ->
      %{
        row: row,
        index: 1000 + row,
        loss: loss,
        share: share,
        norm: abs(share) * 4,
        target: 2.0 + row / 10,
        prediction: 2.1,
        input: [row / 10, -1.0, 56.6]
      }
    end

    examples =
      [example.(3, 87.0, 0.9), example.(7, 1.2, 0.08)] ++
        for(r <- [0, 1, 2, 4, 5, 6], do: example.(r, 0.1 * (r + 1), 0.005)) ++
        [example.(8, 0.4, -0.01)]

    Tycho.emit(%{"loss" => 6.0}, %{
      type: :spike,
      run: "pyfl",
      epoch: 0,
      step: 234,
      median: 1.0,
      ratio: 6.0,
      window: for(i <- 1..50, do: 1.0 + rem(i, 5) / 10),
      flight: %{
        index: 233,
        explained: %{
          n: 9,
          examples: examples,
          median_loss: 0.4,
          layers: [%{name: "0", norm: 3.0}, %{name: "2", norm: 1.0}]
        }
      }
    })
  end

  defp what_if_events do
    emit = fn m, meta -> Tycho.emit(m, meta) end
    # A training in Python that branches itself when asked (train= and state=).
    emit.(%{}, %{
      type: :start,
      run: "pyw",
      epochs: 5,
      learning_rate: 0.01,
      hyperparams: %{},
      branchable: true
    })

    for e <- 0..1,
        do: emit.(%{"validation_loss" => 0.5 - 0.1 * e}, %{type: :epoch, run: "pyw", epoch: e})

    for seed <- 1..3,
        {role, {label, shift}} <- [
          treatment: {"learning_rate=0.05", -0.05},
          placebo: {"placebo", 0.0}
        ] do
      name = Tycho.WhatIf.Follower.branch_name("pyw", 1, label, seed)

      what_if = %{
        experiment: 1,
        role: role,
        seed: seed,
        seeds: [1, 2, 3],
        change: "learning_rate=0.05",
        variant: %{"learning_rate" => 0.05},
        epochs: 2
      }

      emit.(%{}, %{
        type: :start,
        run: name,
        epochs: 4,
        learning_rate: if(role == :treatment, do: 0.05, else: 0.01),
        forked_from: %{run: "pyw", epoch: 1, what_if: what_if}
      })

      for e <- 2..3 do
        v = 0.3 - 0.04 * (e - 2) + shift + 0.004 * seed
        emit.(%{"validation_loss" => v}, %{type: :epoch, run: name, epoch: e})
      end

      emit.(%{}, %{type: :done, run: name, status: :completed})
    end

    # Still training: the widget asks it, and can go on with the change.
    for e <- 2..4,
        do: emit.(%{"validation_loss" => 0.32 - 0.03 * e}, %{type: :epoch, run: "pyw", epoch: e})
  end
end
