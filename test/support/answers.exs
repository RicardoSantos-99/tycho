defmodule Tycho.Answers do
  # Each kind of answer a model gives, in the ways it is written: for the tests of what the
  # widgets do with each. The model is a table (an embedding of the number of the row), so
  # what it answers is planted here, and what is right is known without asking Tycho.
  @n 60

  @doc """
  `[%{kind, name, model, params, x, y, out, activation, truth}]`: `kind` is a row of the tables
  of test/contract_test.exs, `out` what the model answers before its `activation` and `truth` the
  targets, both as lists of rows.
  """
  def all do
    {a, key} = Nx.Random.normal(Nx.Random.key(5), shape: {@n, 48})
    {b, key} = Nx.Random.normal(key, shape: {@n, 48})
    {features, _} = Nx.Random.normal(key, shape: {@n, 5})
    x = Nx.concatenate([Nx.iota({@n, 1}, type: :f32), features], axis: 1)
    # What the model answers, and the targets: the same with something the model does not know.
    near = fn t, by -> Nx.add(t, Nx.multiply(b[[.., 0..(Nx.axis_size(t, 1) - 1)]], by)) end
    three = a[[.., 0..2]]
    twelve = a[[.., 0..11]]
    one = a[[.., 0..0]]
    four = a[[.., 0..3]]
    class = near.(three, 0.8) |> Nx.argmax(axis: 1)
    class12 = near.(twelve, 0.5) |> Nx.argmax(axis: 1)
    yes = near.(one, 0.8) |> Nx.greater(0) |> Nx.as_type(:u8)
    flat_yes = Nx.reshape(yes, {@n})
    pair = Nx.concatenate([Nx.multiply(one, -0.5), Nx.multiply(one, 0.5)], axis: 1)
    # So sure that many probabilities are 1 in f32: only the logits still have an order.
    sure = Nx.multiply(one, 20)
    price = Nx.add(Nx.multiply(one, 25), 200)
    prices = near.(price, 9)
    stars = near.(Nx.add(one, 3), 0.4) |> Nx.round() |> Nx.clip(1, 5)
    hours = Nx.add(Nx.multiply(four, 5), 20)
    later = near.(hours, 2)
    labels = near.(four, 0.8) |> Nx.greater(0.3) |> Nx.as_type(:u8)
    distance = Nx.add(Nx.multiply(Nx.as_type(yes, :f32), 1.5), Nx.abs(b[[.., 1..1]]))
    words = Nx.reshape(a[[.., 0..14]], {@n, 5, 3})
    tags = words |> Nx.add(Nx.reshape(b[[.., 0..14]], {@n, 5, 3})) |> Nx.argmax(axis: 2)
    pixels = Nx.reshape(a[[.., 0..15]], {@n, 4, 4, 1})
    mask = pixels |> Nx.add(Nx.reshape(b[[.., 0..15]], {@n, 4, 4, 1})) |> Nx.greater(0)

    [
      {"one of several classes", "softmax, index", three, :softmax, class},
      {"one of several classes", "softmax, {n, 1}", three, :softmax, Nx.new_axis(class, 1)},
      {"one of several classes", "softmax, one-hot", three, :softmax, hot(class, 3)},
      {"one of several classes", "logits, index", three, nil, class},
      {"one of several classes", "logits, one-hot", three, nil, hot(class, 3)},
      {"one of several classes", "12 classes", twelve, :softmax, class12},
      {"yes or no", "sigmoid, {n, 1}", one, :sigmoid, yes},
      {"yes or no", "sigmoid, {n}", one, :sigmoid, flat_yes},
      {"yes or no", "sigmoid, floats", one, :sigmoid, Nx.as_type(yes, :f32)},
      {"yes or no", "logit, {n, 1}", one, nil, yes},
      {"yes or no", "logit, {n}", one, nil, flat_yes},
      {"yes or no", "very sure logit", sure, nil, yes},
      {"yes or no, in two outputs", "index", pair, :softmax, flat_yes},
      {"yes or no, in two outputs", "one-hot", pair, :softmax, hot(flat_yes, 2)},
      {"a number", "{n, 1}", price, nil, prices},
      {"a number", "{n}", price, nil, Nx.reshape(prices, {@n})},
      {"a number", "from 1 to 5", Nx.add(one, 3), nil, stars},
      {"several numbers", "4", hours, nil, later},
      {"several labels", "sigmoid", four, :sigmoid, labels},
      {"several labels", "logits", four, nil, labels},
      {"a score with no limit", "{n, 1}", distance, nil, yes},
      {"a score with no limit", "{n}", distance, nil, flat_yes},
      {"one for each position", "words, index", words, :softmax, tags},
      {"one for each position", "words, one-hot", words, :softmax, hot(tags, 3)},
      {"one for each position", "pixels", pixels, :sigmoid, mask},
      {"one for each position", "a picture", pixels, nil, Nx.add(pixels, 0.5)},
      {"a copy of its input", "a table", Nx.add(x, Nx.multiply(b[[.., 0..5]], 0.3)), nil, x}
    ]
    |> Enum.map(fn {kind, name, table, act, y} ->
      %{
        kind: kind,
        name: name,
        model: model(Nx.shape(table), act),
        params: params(table),
        x: x,
        y: y,
        out: rows(table),
        activation: act,
        truth: rows(y)
      }
    end)
  end

  defp rows(t), do: t |> Nx.reshape({Nx.axis_size(t, 0), :auto}) |> Nx.to_list()

  defp hot(y, k), do: y |> Nx.new_axis(-1) |> Nx.equal(Nx.iota({k})) |> Nx.as_type(:u8)

  defp model(shape, act) do
    each = shape |> Tuple.delete_at(0) |> Tuple.to_list()

    table =
      Axon.input("x", shape: {nil, 6})
      |> Axon.nx(&Nx.as_type(&1[[.., 0]], :s64))
      |> Axon.embedding(@n, Enum.product(each), name: "table")

    table =
      if length(each) > 1, do: Axon.reshape(table, List.to_tuple([:batch | each])), else: table

    if act, do: Axon.activation(table, act), else: table
  end

  defp params(table) do
    %Axon.ModelState{
      data: %{"table" => %{"kernel" => table |> Nx.reshape({@n, :auto}) |> Nx.as_type(:f32)}},
      parameters: %{"table" => ["kernel"]},
      state: %{},
      frozen_parameters: %{}
    }
  end
end
