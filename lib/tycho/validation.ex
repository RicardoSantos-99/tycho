defmodule Tycho.Validation do
  @moduledoc false
  # The predictions of the validation rows, sent at each epoch by Tycho.Axon.attach/2
  # (`predictions:`): which rows, what they are of, and how often they are right.

  alias Tycho.{Args, Positions, Predict, Predictions}

  @options ~w(samples task classes inputs features categories)a
  @who "Tycho.Axon.attach/2: predictions"

  # As the callbacks for Python: rows sent, enough for the rarer of two classes to have some
  # 300, within so many numbers.
  @rows 2000
  @fewest 200
  @most 20_000
  @numbers 200_000
  @rare 300

  @doc """
  Checks what was asked, before the training, and gives `fn predicted, run, epoch, first? ->
  measured end`: it sends them, `first?` with what is sent once, and answers with the metrics
  of all the rows.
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
    if not Predict.positions?(model, x), do: one_answer!(y)
    kind = Predict.output_kind(model)
    once = once!(x, opts)

    cond do
      task == :regression -> numbers(y, opts, once)
      Predict.positions?(model, x) -> positions(model, x, y, opts, once, kind)
      true -> classes(model, x, y, opts, once, kind)
    end
  end

  defp task!(_model, _x, _y, task) when task in [:classification, :regression], do: task

  defp task!(model, x, y, nil) do
    if not Predict.positions?(model, x) and Predict.number?(model, x, y),
      do: :regression,
      else: :classification
  end

  defp task!(_, _, _, other),
    do:
      raise(
        ArgumentError,
        "#{@who}: task: is :classification or :regression, got: #{inspect(other)}"
      )

  # A label or a number for each row: not several.
  defp one_answer!(y) do
    if not Args.positions?(Nx.shape(y)) and Args.targets(y) == :columns,
      do:
        raise(
          ArgumentError,
          "#{@who}: sends one answer for each row, and the targets have " <>
            "#{div(Nx.size(y), Nx.axis_size(y, 0))} columns that are not one-hot: several " <>
            "numbers a row, or several labels. The widgets that take the model and the data " <>
            "read them: numbers with Tycho.Kino.Regression.new(model, x, y, output: 2), labels " <>
            "one at a time, y[[.., 2]] with Axon.nx(model, & &1[[.., 2..2]])"
        )
  end

  # What is sent with the first epoch: the names, and the rows when asked.
  defp once!(x, opts) do
    if opts[:inputs] do
      unless is_struct(x, Nx.Tensor),
        do: raise(ArgumentError, "#{@who}: inputs: are of a model with one input")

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

  defp most(labels, n, k) do
    most = min(@rows, max(@fewest, div(@numbers, max(k, 1))))
    rare = if k <= 2, do: labels |> Enum.count(&(&1 == 1)) |> then(&min(&1, n - &1)), else: 0
    if rare > 0, do: min(@most, max(most, ceil(@rare * n / rare))), else: most
  end

  defp at(labels, index), do: Nx.tensor(for i <- index, do: elem(labels, i))

  defp rows(t, index) do
    if length(index) == Nx.axis_size(t, 0), do: t, else: Nx.take(t, Nx.tensor(index), axis: 0)
  end
end
