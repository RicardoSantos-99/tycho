defmodule Tycho.Predictions do
  @moduledoc """
  The answers of a model to a fixed set of rows, at each epoch, from a training that
  predicts by itself: one written in Python (`run.predictions`), or a loop of yours.

  > #### Experimental {: .warning}
  >
  > Its functions and options may still change in a 0.x version.

  The widgets that look at predictions take the model and the data, and predict with the
  weights of each epoch. Where the model is not here, they take what the training sends, and
  are made without the model:

      Tycho.Kino.Confusion.new(run: "resnet", classes: ["cat", "dog", "bird"])
      Tycho.Kino.Calibration.new(run: "resnet")
      Tycho.Kino.Threshold.new(run: "fraud", cost: {50, 1})
      Tycho.Kino.Slices.new(run: "fraud", by: [:class, {:feature, "amount"}], features: names)
      Tycho.Kino.Regression.new(run: "prices", target: "price", features: names)

  In Python, before the end of each epoch (the guide "Can I watch a PyTorch training here?"
  has more):

      run.predictions(y_val, logits=model(x_val), inputs=x_val)

  A recording keeps them, and `read/2` gives them back as tensors, for the functions that
  take predictions:

      last = Tycho.Predictions.read("resnet.tycho") |> List.last()
      Tycho.Calibration.measure(last.outputs, last.y)
      Tycho.Threshold.choose(last.outputs, last.y, cost: {50, 1})
  """

  @who "Tycho.Predictions.emit/3"
  @tasks [:classification, :regression]
  @types %{"f32" => {:f, 32}, "u8" => {:u, 8}, "s32" => {:s, 32}}

  # A model whose predictions come made: what Tycho.Predict takes in the place of one.
  defmodule Sent do
    @moduledoc false
    defstruct [:task, :outputs]
  end

  @doc """
  Sends the predictions of an epoch as a `:predictions` event: `outputs` the model's
  probabilities (`{n, classes}`, or the one column of a sigmoid), or the numbers it
  predicts (`task: :regression`), and `y` the class indices (or one-hot rows), or the targets.
  Before the event of the epoch, with the same rows every time.

  Options:
    * `:run`, `:epoch` (counted from 0, as in the other events);
    * `:task`: `:classification` (default) or `:regression`;
    * `:index`: the rows of the data they are (default 0 to n - 1), and `:rows`, how many
      the data has;
    * `:inputs`: the rows of `x`, to be shown with the predictions. Once is enough, at the
      first epoch: the widgets keep them.
  """
  def emit(outputs, y, opts \\ []) do
    Tycho.Args.options!(opts, ~w(run epoch task index rows inputs)a, @who)
    task = Keyword.get(opts, :task, :classification)

    unless task in @tasks,
      do:
        raise(
          ArgumentError,
          "#{@who}: task: is :classification or :regression, got: #{inspect(task)}"
        )

    outputs = Tycho.Args.tensor!(outputs, "outputs")
    y = Tycho.Args.tensor!(y, "y")
    Tycho.Args.same_rows!(outputs, y, {"the predictions", "y"})
    n = Nx.axis_size(outputs, 0)
    Tycho.Args.one_answer!(Nx.shape(outputs), @who, "the predictions have shape")

    {outputs, y} =
      if task == :classification,
        do: {Tycho.Predict.probabilities(outputs), Nx.tensor(Tycho.Examples.labels!(y, @who))},
        else: {number!(outputs, "the predictions"), number!(y, "y")}

    index = Keyword.get_lazy(opts, :index, fn -> Enum.to_list(0..(n - 1)//1) end)

    unless is_list(index) and length(index) == n and
             Enum.all?(index, &(is_integer(&1) and &1 >= 0)),
           do: raise(ArgumentError, "#{@who}: index: expected a list of #{n} rows")

    inputs = opts[:inputs] && Tycho.Args.tensor!(opts[:inputs], "inputs")
    if inputs, do: Tycho.Args.same_rows!(inputs, y, {"inputs", "y"})

    Tycho.emit(%{}, %{
      type: :predictions,
      run: opts[:run],
      epoch: opts[:epoch],
      predictions: %{
        task: to_string(task),
        shape: Tuple.to_list(Nx.shape(outputs)),
        outputs: f32(outputs),
        y: f32(y),
        index: for(i <- index, into: <<>>, do: <<i::32-little>>),
        rows: opts[:rows] || Enum.max(index) + 1,
        inputs: inputs && packed(inputs)
      }
    })
  end

  defp number!(t, what) do
    n = Nx.axis_size(t, 0)

    unless Nx.size(t) == n,
      do:
        raise(
          ArgumentError,
          "#{@who}: one number for each row, and #{what} have shape #{inspect(Nx.shape(t))}"
        )

    Nx.reshape(t, {n, 1})
  end

  defp f32(t), do: t |> Nx.as_type(:f32) |> Nx.to_binary()

  defp packed(t) do
    {name, type} =
      case Nx.type(t) do
        {:u, 8} -> {"u8", {:u, 8}}
        {kind, _} when kind in [:s, :u] -> {"s32", {:s, 32}}
        _ -> {"f32", {:f, 32}}
      end

    data = t |> Nx.as_type(type) |> Nx.to_binary()
    %{shape: Tuple.to_list(Nx.shape(t)), type: name, data: data}
  end

  @doc """
  The predictions in a recording, an entry for each epoch, of its last training (or of the
  one named `:run`):

    * `:run`, `:epoch`;
    * `:task`: `:classification` or `:regression`;
    * `:outputs`: the probabilities, `{n, classes}` (two columns for a sigmoid), or the
      numbers predicted, `{n, 1}`; `:y`: the class of each row, or its target;
    * `:index`: which rows of the data they are, and `:rows`, how many it has;
    * `:inputs`: the rows themselves (`nil` when the training sent none), or `:texts`;
    * `:classes` and `:features`: their names, if it gave them.
  """
  def read(path, opts \\ []) when is_binary(path) do
    Tycho.Args.options!(opts, [:run], "Tycho.Predictions.read/2")
    wanted = opts[:run] && to_string(opts[:run])

    path
    |> Tycho.Recorder.stream()
    |> Enum.reduce({nil, []}, fn {_, _, meta}, {run, found} ->
      name = meta[:run] && to_string(meta[:run])

      cond do
        wanted != nil and name != wanted -> {run, found}
        # Trained again, or another one: from an epoch on when it goes on from there.
        meta[:type] == :start -> {name, before(found, name, meta[:epoch])}
        meta[:type] != :predictions -> {run, found}
        true -> {name, [Map.put(from_event!(meta), :run, meta[:run]) | found]}
      end
    end)
    |> then(fn {run, found} ->
      found |> Enum.filter(&(name(&1.run) == run)) |> Enum.reverse() |> with_inputs()
    end)
  end

  defp name(run), do: run && to_string(run)

  defp before(found, name, epoch) when is_integer(epoch) and epoch > 0,
    do: Enum.reject(found, &(name(&1.run) == name and &1.epoch >= epoch))

  defp before(found, name, _), do: Enum.reject(found, &(name(&1.run) == name))

  # They come once, with the first epoch of the same rows.
  defp with_inputs(epochs) do
    {epochs, _} =
      Enum.map_reduce(epochs, nil, fn e, last ->
        once = [:inputs, :texts, :classes, :features]

        e =
          if last && Enum.all?(once, &(e[&1] == nil)) && e.index == last.index,
            do: Map.merge(e, Map.take(last, once)),
            else: e

        {e, e}
      end)

    epochs
  end

  @doc false
  # A :predictions event as tensors; raises when it is not well formed.
  def from_event!(%{predictions: %{shape: [n, k], outputs: outputs, y: y} = p} = meta)
      when is_integer(n) and is_integer(k) and n > 0 and k > 0 and
             byte_size(outputs) == 4 * n * k and byte_size(y) == 4 * n do
    task = if p[:task] == "regression", do: :regression, else: :classification
    outputs = outputs |> Nx.from_binary(:f32) |> Nx.reshape({n, k})
    y = Nx.from_binary(y, :f32)

    index =
      case p[:index] do
        i when is_binary(i) and byte_size(i) == 4 * n -> for <<r::32-little <- i>>, do: r
        _ -> Enum.to_list(0..(n - 1)//1)
      end

    %{
      epoch: meta[:epoch],
      task: task,
      outputs: if(task == :classification, do: two(outputs), else: outputs),
      y: if(task == :classification, do: Nx.as_type(y, :s64), else: y),
      index: index,
      rows: max(p[:rows] || 0, Enum.max(index) + 1),
      inputs: inputs(p[:inputs], n),
      texts: names(p[:texts], n),
      classes: names(p[:classes], nil),
      features: names(p[:features], nil)
    }
  end

  def from_event!(_),
    do:
      raise(ArgumentError, "the predictions of this epoch are not as run.predictions sends them")

  defp names([_ | _] = names, n) when n == nil or length(names) == n, do: names
  defp names(_, _), do: nil

  @doc false
  # What is wrong with the images of an event, or nil.
  def misread(%{predictions: %{inputs: %{shape: [n | _]} = sent}} = meta) when is_integer(n) do
    with %Nx.Tensor{} = x <- inputs(sent, n),
         {h, w, 3, order} <- Tycho.Image.guess(x) do
      # Python sends the images it was given with the channels first with them last: as they
      # were, they may be either.
      turned = if order == :last, do: Nx.transpose(x, axes: [0, 3, 1, 2])

      Tycho.Image.misread(x, {h, w, 3, order}, meta[:language]) ||
        (turned && Tycho.Image.misread(turned, {h, w, 3, :first}, meta[:language]))
    else
      _ -> nil
    end
  end

  def misread(_), do: nil

  # The one column of a sigmoid, as the two classes there are.
  defp two(outputs) do
    if Nx.axis_size(outputs, 1) == 1,
      do: Nx.concatenate([Nx.subtract(1, outputs), outputs], axis: 1),
      else: outputs
  end

  defp inputs(%{shape: [n | _] = shape, type: type, data: data}, n)
       when is_map_key(@types, type) do
    {_, bits} = type = @types[type]

    if byte_size(data) == div(bits, 8) * Enum.product(shape),
      do: data |> Nx.from_binary(type) |> Nx.reshape(List.to_tuple(shape))
  end

  defp inputs(_, _), do: nil
end
