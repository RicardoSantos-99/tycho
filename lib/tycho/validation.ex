defmodule Tycho.Validation do
  @moduledoc false
  # The predictions of the validation rows, sent at each epoch by Tycho.Axon.attach/2
  # (`predictions:`): which rows, what they are of, and how often they are right.

  alias Tycho.{Anomaly, Args, Labels, Positions, Predict, Predictions}

  @options ~w(samples task classes inputs features categories anomalies)a
  @who "Tycho.Axon.attach/2: predictions"

  # As the callbacks for Python: rows sent, enough for the rarer of two classes to have some
  # 300, within so many numbers.
  @rows 2000
  @fewest 200
  @most 20_000
  @numbers 200_000
  @rare 300
  # The answers measured at each epoch, of several labels a row: about a second of them.
  @measured 500_000
  # Of a model that copies, some 8 bytes are sent of each row.
  @most_copied 50_000

  @doc """
  Checks what was asked, before the training, and gives `fn predicted, run, epoch, first? ->
  measured end`: it sends them, `first?` with what is sent once, and answers with the metrics
  of all the rows. Of a model that copies a table, `{rows, fun}`: it is asked for its copies of
  those rows too, and the function takes `{predicted, theirs}`.
  """
  def sender!(model, x, y, asked) do
    opts = if asked == true, do: [], else: asked

    unless is_list(opts) and Keyword.keyword?(opts),
      do: raise(ArgumentError, "#{@who}: is true or a list of options, got: #{inspect(asked)}")

    Args.options!(opts, @options, @who)
    samples = opts[:samples]

    unless samples == nil or (is_integer(samples) and samples > 0),
      do: raise(ArgumentError, "#{@who}: samples: is how many, got: #{inspect(samples)}")

    task = task!(model, x, y, opts[:task])

    if task == :copies do
      copies(x, y, opts)
    else
      if opts[:anomalies] != nil,
        do:
          raise(
            ArgumentError,
            "#{@who}: anomalies: are of a model that copies its input, and the targets of " <>
              "validation: are not its rows"
          )

      if task != :labels and not Predict.positions?(model, x), do: one_answer!(y)
      kind = Predict.output_kind(model)
      once = once!(x, y, opts)

      cond do
        task == :regression -> numbers(y, opts, once)
        task == :labels -> labels(model, x, y, opts, once, kind)
        Predict.positions?(model, x) -> positions(model, x, y, opts, once, kind)
        true -> classes(model, x, y, opts, once, kind)
      end
    end
  end

  defp task!(_model, _x, _y, task) when task in [:classification, :regression, :labels, :copies],
    do: task

  defp task!(model, x, y, nil) do
    cond do
      copies?(model, x, y) -> :copies
      Predict.positions?(model, x) -> :classification
      Args.labels?(y) -> :labels
      Predict.number?(model, x, y) -> :regression
      true -> :classification
    end
  end

  defp task!(_, _, _, other),
    do:
      raise(
        ArgumentError,
        "#{@who}: task: is :classification, :regression, :labels or :copies, got: " <>
          inspect(other)
      )

  # An autoencoder: the targets are the input, and there is an output for each value of it.
  defp copies?(model, %Nx.Tensor{} = x, %Nx.Tensor{} = y) do
    values(Nx.shape(x)) > 1 and same?(x, y) and
      case Predict.output_shape(model, x) do
        shape when is_tuple(shape) -> values(shape) == values(Nx.shape(x))
        _ -> false
      end
  end

  defp copies?(_model, _x, _y), do: false

  defp values(shape), do: shape |> Tuple.delete_at(0) |> Tuple.product()

  defp same?(x, y) do
    Nx.size(x) == Nx.size(y) and Nx.axis_size(x, 0) == Nx.axis_size(y, 0) and
      x |> Nx.reshape(Nx.shape(y)) |> Nx.equal(y) |> Nx.all() |> Nx.to_number() == 1
  end

  # A label or a number for each row: not several.
  defp one_answer!(y) do
    if not Args.positions?(Nx.shape(y)) and Args.targets(y) == :columns,
      do:
        raise(
          ArgumentError,
          "#{@who}: sends one answer for each row, and the targets have " <>
            "#{div(Nx.size(y), Nx.axis_size(y, 0))} columns that are neither one-hot nor labels " <>
            "(only 0 and 1): several numbers a row. Tycho.Kino.Regression.new(model, x, y, " <>
            "output: 2) takes the model and the data, and reads one of them"
        )
  end

  # What is sent with the first epoch: the names, and the rows when asked.
  defp once!(x, y, opts) do
    if x = sent_rows!(opts[:inputs], x, y) do
      features = Args.names!(opts[:features], "features")
      Args.categories!(opts[:categories], features)
      {x, Keyword.take(opts, [:classes, :features, :categories])}
    else
      for key <- [:features, :categories],
          opts[key] != nil,
          do: raise(ArgumentError, "#{@who}: #{key}: are of the rows, sent with inputs: true")

      {nil, Keyword.take(opts, [:classes])}
    end
  end

  defp sent_rows!(asked, _x, _y) when asked in [nil, false], do: nil
  defp sent_rows!(true, %Nx.Tensor{} = x, _y), do: x

  defp sent_rows!(true, _x, _y),
    do:
      raise(
        ArgumentError,
        "#{@who}: inputs: true is of a model with one input. Of several, give the rows to " <>
          "send, the inputs side by side: inputs: Nx.stack([a, b], axis: 1)"
      )

  defp sent_rows!(%Nx.Tensor{} = rows, _x, y) do
    Args.same_rows!(rows, y, {"#{@who}: inputs:", "y"})
    rows
  end

  defp sent_rows!(other, _x, _y),
    do:
      raise(
        ArgumentError,
        "#{@who}: inputs: is true or a tensor with the rows to send, got: " <>
          inspect(other, limit: 5)
      )

  defp classes(model, x, y, opts, {inputs, names}, kind) do
    labels = Tycho.Examples.labels!(y, @who)
    k = Predict.outputs(model, x)
    Predict.check_classes!(labels, k, @who)
    Predict.check_columns!(y, k, @who)
    n = length(labels)
    index = Args.evenly(n, opts[:samples] || most(labels, n, k || 2))
    {labels, some} = {Nx.tensor(labels), labels |> List.to_tuple() |> at(index)}

    fn predicted, run, epoch, first? ->
      predicted = Nx.reshape(predicted, {n, :auto})
      measured = predicted |> Positions.read_rows!(labels, @who, kind) |> Positions.measure()
      send = [run: run, epoch: epoch, index: index, rows: n]
      once = if first?, do: [inputs: inputs && rows(inputs, index)] ++ names, else: []

      predicted
      |> rows(index)
      |> Predict.probabilities(kind)
      |> Predictions.emit(some, send ++ once)

      %{"validation_accuracy" => measured.accuracy}
    end
  end

  defp labels(model, x, y, opts, {inputs, names}, kind) do
    # The names, before the training.
    %{n: n, k: k} = Labels.setup!(y, [labels: opts[:classes]], @who)

    if Predict.outputs(model, x) not in [nil, k],
      do:
        raise(
          ArgumentError,
          "#{@who}: the targets have #{k} labels a row, and the model gives " <>
            "#{Predict.outputs(model, x)} numbers"
        )

    index = Args.evenly(n, opts[:samples] || most([], n, k))
    some = rows(y, index)
    measured = Args.evenly(n, div(@measured, k))
    setup = y |> rows(measured) |> Labels.setup!([], @who)

    fn predicted, run, epoch, first? ->
      probs =
        predicted
        |> Nx.reshape({n, :auto})
        |> Nx.as_type(:f32)
        |> Nx.backend_copy(Nx.BinaryBackend)
        |> Labels.probabilities(kind)

      seen = probs |> rows(measured) |> Labels.observe(setup, @who)
      send = [run: run, epoch: epoch, task: :labels, index: index, rows: n]
      once = if first?, do: [inputs: inputs && rows(inputs, index)] ++ names, else: []
      probs |> rows(index) |> Predictions.emit(some, send ++ once)

      for key <- [:f1, :average_precision],
          v = seen[key],
          into: %{},
          do: {"validation_#{key}", v}
    end
  end

  defp positions(model, x, y, opts, {inputs, names}, kind) do
    if inputs,
      do: raise(ArgumentError, "#{@who}: inputs: are not sent with an answer for each position")

    model
    |> Predict.output_shape(x)
    |> put_elem(0, Nx.axis_size(y, 0))
    |> Positions.check!(y, @who)

    fn predicted, run, epoch, first? ->
      read = Positions.read!(predicted, y, @who, kind)
      measured = Positions.measure(read)
      {index, some, classes} = Positions.pick(read, opts[:samples])
      send = [run: run, epoch: epoch, index: index, rows: Nx.size(read.y)]

      some
      |> Predict.probabilities(kind)
      |> Predictions.emit(classes, send ++ if(first?, do: names, else: []))

      found = %{"validation_accuracy" => measured.accuracy}
      # The overlap is said of masks; of the words of a text it is not.
      if Nx.rank(predicted) > 3,
        do: Map.put(found, "validation_iou", measured.iou),
        else: found
    end
  end

  defp numbers(y, opts, {inputs, names}) do
    n = Nx.axis_size(y, 0)

    unless Nx.size(y) == n,
      do:
        raise(
          ArgumentError,
          "#{@who}: one number for each row, and the targets have shape #{inspect(Nx.shape(y))}"
        )

    index = Args.evenly(n, opts[:samples] || @rows)
    some = y |> Nx.reshape({n}) |> rows(index)

    fn predicted, run, epoch, first? ->
      send = [run: run, epoch: epoch, task: :regression, index: index, rows: n]
      once = if first?, do: [inputs: inputs && rows(inputs, index)] ++ names, else: []
      predicted |> rows(index) |> Predictions.emit(some, send ++ once)
      %{}
    end
  end

  # Compared with the targets: the rows themselves, or what they are to become (without noise).
  defp copies(x, y, opts) do
    for key <- [:classes, :categories],
        opts[key] != nil,
        do: raise(ArgumentError, "#{@who}: #{key}: is not of a model that copies its input")

    named = Keyword.take(opts, [:anomalies, :features])
    %{n: n, there: there, hits: hits, kind: kind, k: k} = whole = Anomaly.setup!(y, named, @who)
    enough = if there, do: max(@rows, ceil(@rare * n / there)), else: @rows
    index = Args.evenly(n, opts[:samples] || min(enough, @most_copied))
    some = hits && hits |> Nx.tensor() |> rows(index)

    setup =
      if length(index) == n,
        do: whole,
        else: y |> rows(index) |> Anomaly.setup!(Keyword.replace(named, :anomalies, some), @who)

    measured = Args.evenly(n, @measured)
    marks = hits && hits |> List.to_tuple() |> pick(measured)

    send = fn {predicted, shuffled}, run, epoch, _first? ->
      sent = [run: run, epoch: epoch, index: index, rows: n] ++ Keyword.take(opts, [:features])
      seen = predicted |> rows(index) |> Predictions.emit_copies(shuffled, setup, sent)

      order =
        cond do
          hits == nil -> nil
          index == measured -> seen
          true -> order(predicted, y, measured, marks)
        end

      for key <- [:auc, :average_precision],
          v = order[key],
          into: %{},
          do: {"validation_#{key}", v}
    end

    # (As the panel, which asks it of the rows it has.)
    if kind == :columns and k > 1 and is_struct(x, Nx.Tensor) and same?(x, y),
      do: {x |> rows(index) |> Anomaly.shuffle(), send},
      else: fn predicted, run, epoch, first? -> send.({predicted, nil}, run, epoch, first?) end
  end

  defp order(predicted, y, measured, marks) do
    predicted
    |> rows(measured)
    |> Anomaly.errors(rows(y, measured))
    |> Nx.to_flat_list()
    |> Anomaly.order(marks)
  end

  defp most(labels, n, k) do
    most = min(@rows, max(@fewest, div(@numbers, max(k, 1))))
    rare = if k <= 2, do: labels |> Enum.count(&(&1 == 1)) |> then(&min(&1, n - &1)), else: 0
    if rare > 0, do: min(@most, max(most, ceil(@rare * n / rare))), else: most
  end

  defp at(labels, index), do: labels |> pick(index) |> Nx.tensor()
  defp pick(values, index), do: for(i <- index, do: elem(values, i))

  defp rows(t, index) do
    if length(index) == Nx.axis_size(t, 0), do: t, else: Nx.take(t, Nx.tensor(index), axis: 0)
  end
end
