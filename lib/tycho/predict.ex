defmodule Tycho.Predict do
  # Axon is optional: these calls are only made with an Axon model.
  @compile {:no_warn_undefined,
            [
              Axon,
              Polaris.Optimizers,
              {Tycho.Topology, :named_nodes, 1},
              {Tycho.Topology, :from_axon, 1}
            ]}

  @moduledoc false
  # Turns a model into `fn params, x -> probabilities end`, computed with Nx on the server,
  # so widgets work with any Axon model (convolutions, dropout, normalization...) and do
  # not ship the weights to the browser.
  #
  # Where the model is not the whole prediction (the moves a game allows, two networks
  # together), a function stands for it: `fn params, x -> output end`, or `fn params, x,
  # rows -> output end` when it needs something else of each row: `rows` is a tensor with
  # the index of each one in the data given, as the widgets work on a sample and in batches.
  #
  # The result is always `{samples, classes}` with rows that sum to 1: a single output is
  # read as P(class 1) (sigmoid applied if it is not already in [0, 1]); several outputs
  # get a softmax unless they already are between 0 and 1, and then are divided by their sum.

  require Logger

  @batch 1024
  @percent "the probabilities of each row add up to 100: they are percentages. Divide them by 100"

  def build(model, rows \\ nil, labels \\ [])

  # Predicted where the training is: what comes in the place of the weights.
  def build(%Tycho.Predictions.Sent{}, _rows, _labels), do: fn outputs, _x -> outputs end

  def build(model, rows, labels) do
    run = run(model, rows)
    kind = output_kind(model)
    # Of numbers to predict, that they are no classes is what is told, by who has the labels.
    classes? = Enum.all?(labels, &(&1 < 2))

    fn params, x ->
      out = run.(params, x)

      # Once: a widget reads the same model at every epoch.
      if classes? and score?(out, kind) and Process.put(:tycho_score_said, true) == nil,
        do: warn_score(out, "Tycho")

      probabilities(out, kind)
    end
  end

  @doc false
  # As `build/2`, with what the probabilities no longer say: `{probabilities, order, score?}`.
  # See `order/2` and `score?/2`.
  def read(model, rows \\ nil)

  def read(%Tycho.Predictions.Sent{}, _rows), do: fn outputs, _x -> {outputs, nil, false} end

  def read(model, rows) do
    run = run(model, rows)
    kind = output_kind(model)

    fn params, x ->
      out = run.(params, x)
      {probabilities(out, kind), order(out, kind), score?(out, kind)}
    end
  end

  @doc false
  # What puts the rows in the order of class 1, of two: the logits themselves, as from 17 on
  # their probability is 1 in f32, and the rows the model is most sure of would all be alike.
  # nil when the probabilities say all there is.
  def order(out, kind \\ :auto) do
    # (An infinite would come as an atom, and be sorted above every number.)
    out =
      out
      |> Nx.as_type(:f32)
      |> Nx.reshape({Nx.axis_size(out, 0), :auto})
      |> Nx.clip(-1.0e38, 1.0e38)

    case Nx.axis_size(out, 1) do
      1 -> if not probs?(kind, finite(out), false), do: Nx.to_flat_list(out)
      2 -> if logits?(out, kind), do: Nx.to_flat_list(Nx.subtract(out[[.., 1]], out[[.., 0]]))
      _ -> nil
    end
  end

  defp logits?(_out, :logits), do: true
  defp logits?(_out, :probs), do: false

  defp logits?(out, :auto) do
    seen = finite(out)
    not (probs?(:auto, seen, true) or shares?(seen) or percent?(seen))
  end

  @doc false
  # One number a row, none below 0 and some above 1, of a model not known to give logits: more
  # likely how large something is (an error, a distance) than a logit, whose yes starts at 0.
  # Of a few rows it says nothing: the logits of three of class 1 are all above 0.
  @few 10
  def score?(out, kind \\ :auto) do
    out = Nx.reshape(out, {Nx.axis_size(out, 0), :auto})

    if kind == :auto and Nx.axis_size(out, 1) == 1 and Nx.axis_size(out, 0) >= @few do
      seen = finite(out)
      {low, high} = {Nx.to_number(Nx.reduce_min(seen)), Nx.to_number(Nx.reduce_max(seen))}
      is_number(low) and low >= 0 and (not is_number(high) or high > 1)
    else
      false
    end
  end

  @doc false
  def score_title, do: "These look like scores, not probabilities"

  @doc false
  # For what gives numbers and has no place for words.
  def warn_score(out, who) do
    if score?(out), do: Logger.warning("#{who}: #{score_title()}. #{score_says()}")
    out
  end

  @doc false
  def score_says,
    do:
      "One number a row, none below 0 and some above 1: an error or a distance? They are read " <>
        "as logits, which answer class 1 from 0 on, so every row is of class 1. Give " <>
        "score / (score + 1), which is between 0 and 1 in the same order. A threshold t is " <>
        "then a score of t / (1 - t). For a model that copies its input, see Tycho.Anomaly."

  @doc false
  # `fn params, x -> output end`, in batches, as the model gives it. `rows` are the indices
  # of the rows of `x` in the data they were taken from (all of it, without them).
  def run(model, rows \\ nil)
  def run(%Tycho.Predictions.Sent{}, _rows), do: fn outputs, _x -> outputs end

  def run(model, rows) do
    raw = raw(model)

    if is_function(raw, 3) do
      fn params, x ->
        n = Nx.axis_size(x, 0)
        rows = if rows, do: Nx.tensor(rows, type: :s64), else: Nx.iota({n}, type: :s64)
        batched({x, rows}, fn {x, rows} -> Tycho.Busy.run(fn -> raw.(params, x, rows) end) end)
      end
    else
      fn params, x -> batched(x, fn x -> Tycho.Busy.run(fn -> raw.(params, x) end) end) end
    end
  end

  # Whether the model already outputs probabilities (:probs), scores to be squashed
  # (:logits) or we cannot tell (:auto, decided by the values).
  @probs ~w(sigmoid hard_sigmoid softmax)

  @doc false
  def output_kind(%{layers: layers}),
    do: if(List.last(layers).activation in @probs, do: :probs, else: :logits)

  def output_kind(%{__struct__: Axon, output: id, nodes: nodes}) do
    case nodes[id] do
      %{op_name: op} when op in [:sigmoid, :hard_sigmoid, :softmax] -> :probs
      %{op_name: op} when op in [:dense, :linear, :bias, :conv] -> :logits
      _ -> :auto
    end
  end

  def output_kind(_), do: :auto

  @doc false
  # How many numbers the model gives per row, or nil when that takes running it (a function,
  # several inputs).
  def outputs(%Tycho.Predictions.Sent{outputs: k}, _x), do: k
  def outputs(%{layers: layers}, _x), do: List.last(layers).units

  def outputs(model, x) do
    if Code.ensure_loaded?(Axon) and is_struct(model, Axon) do
      shape = output_shape(model, x)
      shape && Tuple.product(shape)
    end
  end

  @doc false
  # Of one row; nil for a model with several outputs. The `x` of several inputs is a map or a
  # tuple of them.
  def output_shape(model, x) do
    case Axon.get_output_shape(model, template(x)) do
      %Nx.Tensor{shape: shape} -> shape
      shape when is_tuple(shape) -> shape
    end
  rescue
    _ -> nil
  end

  @doc false
  # That of one row.
  def template(%Nx.Tensor{} = x), do: Nx.template(put_elem(Nx.shape(x), 0, 1), Nx.type(x))
  def template(%{} = x), do: Map.new(x, fn {name, t} -> {name, template(t)} end)

  def template(x) when is_tuple(x),
    do: x |> Tuple.to_list() |> Enum.map(&template/1) |> List.to_tuple()

  @doc false
  # Raises when the model gives an answer for each position of a row. What a function gives is
  # not known before it runs.
  def one_answer!(model, x, who) do
    if positions?(model, x),
      do:
        model
        |> output_shape(x)
        |> put_elem(0, Tycho.Inputs.rows(x))
        |> Tycho.Args.one_answer!(who, "the model gives")

    :ok
  end

  @doc false
  def positions?(model, x) do
    shape = Code.ensure_loaded?(Axon) and is_struct(model, Axon) and output_shape(model, x)
    is_tuple(shape) and Tycho.Args.positions?(shape)
  end

  @doc false
  # Does the model predict a number and not a class? One output, without a sigmoid, says it
  # when the targets are beyond 0 and 1, or when nothing is known of them.
  def number?(model, x, y \\ nil)
  def number?(%Tycho.Predictions.Sent{task: task}, _x, _y), do: task == :regression

  def number?(model, x, y) do
    cond do
      y && Nx.rank(y) > 1 && Nx.axis_size(y, Nx.rank(y) - 1) > 1 -> false
      y && binary?(y) -> false
      outputs(model, x) != 1 -> false
      true -> y != nil or output_kind(model) != :probs
    end
  end

  defp binary?(y),
    do: y |> Nx.equal(0) |> Nx.logical_or(Nx.equal(y, 1)) |> Nx.all() |> Nx.to_number() == 1

  @doc false
  # The labels must be among the classes the model has: the one that is beyond them would
  # otherwise count as an error like any other.
  def check_classes!(labels, k, who) when is_integer(k) do
    top = Enum.max(labels, fn -> 0 end)
    low = Enum.min(labels, fn -> 0 end)

    cond do
      low < 0 ->
        raise ArgumentError,
              "#{who}: a label is #{low}: the classes are counted from 0. Rows without a " <>
                "label are to be left out"

      k == 1 and top > 1 ->
        raise ArgumentError,
              "#{who}: the model gives one number per row and a target is #{top}: this is a " <>
                "number to predict and not a class. For those, see Tycho.Kino.Regression"

      top >= max(k, 2) ->
        raise ArgumentError,
              "#{who}: a label is #{top}, but the model gives #{max(k, 2)} class " <>
                "probabilities (labels 0 to #{max(k, 2) - 1})" <>
                if(k == 2,
                  do:
                    ". If it gives one number per row, this is a regression: " <>
                      "Tycho.Kino.Regression, or task: :regression in Tycho.Slices and " <>
                      "Tycho.Kino.Attribution",
                  else: ""
                )

      true ->
        :ok
    end
  end

  def check_classes!(_labels, nil, _who), do: :ok

  @doc false
  # One-hot rows have a column per class of the model.
  def check_columns!(y, k, who) do
    columns = div(Nx.size(y), Nx.axis_size(y, 0))

    if k != nil and columns > 1 and columns != max(k, 2),
      do:
        raise(
          ArgumentError,
          "#{who}: y has a column for each of #{columns} classes, the model #{max(k, 2)} classes"
        )

    :ok
  end

  @doc false
  def check_input!(%{input: %{units: n}}, x) do
    unless match?({_, ^n}, Nx.shape(x)),
      do: raise(ArgumentError, "x must have shape {samples, #{n}}, got: #{inspect(Nx.shape(x))}")

    :ok
  end

  # (Of several inputs, `Tycho.Inputs.inputs!/3` has.)
  def check_input!(_model, x) when is_map(x) and not is_struct(x), do: :ok

  def check_input!(model, x) do
    with true <- Code.ensure_loaded?(Axon) and is_struct(model, Axon),
         [{_name, shape}] when is_tuple(shape) <- Map.to_list(Axon.get_inputs(model)),
         expected = shape |> Tuple.to_list() |> tl(),
         false <- Enum.any?(expected, &is_nil/1) do
      actual = x |> Nx.shape() |> Tuple.to_list() |> tl()

      if actual != expected do
        raise ArgumentError,
              "x must have shape #{inspect(List.to_tuple([:samples | expected]))}, got: #{inspect(Nx.shape(x))}"
      end

      :ok
    else
      _ -> :ok
    end
  end

  @doc false
  def raw(fun) when is_function(fun, 2),
    do: fn params, x -> params |> data() |> fun.(x) |> output!(x) end

  def raw(fun) when is_function(fun, 3),
    do: fn params, x, rows -> params |> data() |> fun.(x, rows) |> output!(x) end

  def raw(fun) when is_function(fun),
    do:
      raise(
        ArgumentError,
        "a prediction function takes the weights and x, and the index of each row if it " <>
          "needs them: fn params, x -> ... end or fn params, x, rows -> ... end, got: " <>
          inspect(fun)
      )

  def raw(%{input: %{units: _}, layers: _} = topology) do
    fn params, x -> topology |> Tycho.Topology.forward(params, x) |> List.last() end
  end

  def raw(model) do
    if Code.ensure_loaded?(Axon) and is_struct(model, Axon) do
      {_init, predict} = Axon.build(model, mode: :inference)
      axon = fn params, x -> predict.(model_state(params), x) end

      # A chain of dense layers on the binary backend, with nothing to compile it: the same
      # computation through Tycho.Topology, whose products are several times faster there.
      # Compiled (EXLA), the model itself is faster, wherever the rows are.
      case dense_chain(model) do
        nil ->
          axon

        topology ->
          fn params, x ->
            if Tycho.Linalg.binary?(x) and not compiled?() do
              topology |> Tycho.Topology.forward(data(params), x) |> List.last()
            else
              axon.(params, x)
            end
          end
      end
    else
      raise ArgumentError,
            "expected an Axon model, a topology or a prediction function, got: #{inspect(model)}"
    end
  end

  defp compiled?,
    do: Nx.Defn.default_options()[:compiler] not in [nil, Nx.Defn.Evaluator]

  defp output!(%Nx.Tensor{} = out, x) do
    rows = Tycho.Inputs.rows(x)

    if Nx.rank(out) > 0 and Nx.axis_size(out, 0) == rows,
      do: out,
      else: wrong_output!("shape #{inspect(Nx.shape(out))}", rows)
  end

  defp output!(other, x), do: wrong_output!(inspect(other, limit: 5), Tycho.Inputs.rows(x))

  defp wrong_output!(got, rows),
    do:
      raise(
        ArgumentError,
        "the prediction function must return a tensor with a row per row of x (#{rows}), got: " <>
          got
      )

  defp dense_chain(model) do
    Tycho.Topology.from_axon(model)
  rescue
    _ -> nil
  end

  defp data(%{__struct__: Axon.ModelState, data: data}), do: data
  defp data(%{__struct__: Axon.Loop.State} = state), do: state |> model_state() |> data()
  defp data(params), do: params

  @doc false
  def model_state(%{__struct__: Axon.ModelState} = state), do: state

  # What `Axon.Loop.run/4` returns on Axon 0.9, with the weights inside.
  def model_state(%{__struct__: Axon.Loop.State, step_state: %{model_state: state}}), do: state

  def model_state(params) do
    # A module nobody has called yet is not loaded, and then it exports nothing.
    if Code.ensure_loaded?(Axon.ModelState) and function_exported?(Axon.ModelState, :new, 1),
      do: apply(Axon.ModelState, :new, [params]),
      else: params
  end

  @doc false
  def batched({x, rows}, fun) do
    n = Nx.axis_size(x, 0)

    if n != Nx.axis_size(rows, 0),
      do: raise(ArgumentError, "x has #{n} rows, but #{Nx.axis_size(rows, 0)} indices")

    if n <= @batch do
      fun.({x, rows})
    else
      [x, rows]
      |> Enum.map(&Nx.to_batched(&1, @batch, leftover: :repeat))
      |> Enum.zip_with(fn [x, rows] -> fun.({x, rows}) end)
      |> Nx.concatenate()
      |> Nx.slice_along_axis(0, n)
    end
  end

  def batched(x, fun) do
    n = Tycho.Inputs.rows(x)

    if n <= @batch do
      fun.(x)
    else
      x
      |> Tycho.Inputs.tensors()
      |> Enum.map(&Nx.to_batched(&1, @batch, leftover: :repeat))
      |> Enum.zip_with(&fun.(Tycho.Inputs.put(x, &1)))
      |> Nx.concatenate()
      |> Nx.slice_along_axis(0, n)
    end
  end

  @doc false
  # Predictions given, with one column per class. A single one (what a sigmoid gives) is
  # the probability of class 1, or its logit; the others are left as they are.
  def columns(%Nx.Tensor{} = p) do
    case Nx.shape(p) do
      {n} -> p |> Nx.reshape({n, 1}) |> probabilities()
      {_, 1} -> probabilities(p)
      _ -> p
    end
  end

  @doc false
  def probabilities(out, kind \\ :auto) do
    out = out |> Nx.as_type(:f32) |> Nx.reshape({Nx.axis_size(out, 0), :auto})
    # What they are is told from the rows that are all numbers: a row of NaN says nothing.
    seen = finite(out)

    case Nx.axis_size(out, 1) do
      1 ->
        # Of a logit, 1 - p would be 0 from 17 on.
        other =
          if probs?(kind, seen, false),
            do: Nx.subtract(1, out),
            else: out |> Nx.negate() |> Nx.sigmoid()

        p = if probs?(kind, seen, false), do: out, else: Nx.sigmoid(out)
        Nx.concatenate([other, p], axis: 1)

      _ ->
        cond do
          kind == :logits -> Tycho.Topology.activate(out, "softmax")
          probs?(kind, seen, true) and (kind == :auto or ones?(seen)) -> out
          kind == :probs or shares?(seen) -> shares(out)
          percent?(seen) -> raise ArgumentError, @percent
          true -> Tycho.Topology.activate(out, "softmax")
        end
    end
  end

  # The rows with no NaN in them (an infinity is a forbidden move, and says something); all
  # of them when there is none.
  defp finite(out) do
    nan = out |> Nx.is_nan() |> Nx.any(axes: [1]) |> Nx.to_flat_list()

    case for({0, i} <- Enum.with_index(nan), do: i) do
      [] -> out
      rows -> if length(rows) == length(nan), do: out, else: Nx.take(out, Nx.tensor(rows))
    end
  end

  # Scores between 0 and 1 in all the rows are no logits: probabilities with some taken away
  # (the moves a game does not allow), rounded to two places, or of a sigmoid per class.
  # Each is then its share of the row.
  defp shares?(out), do: in_unit?(out) and Nx.to_number(Nx.reduce_min(sums(out))) > 0

  defp shares(out) do
    Nx.divide(out, out |> Nx.sum(axes: [1], keep_axes: true) |> Nx.max(1.0e-30))
  end

  defp percent?(out) do
    low = Nx.to_number(Nx.reduce_min(out))
    is_number(low) and low >= 0 and near?(sums(out), 100, 1.5)
  end

  defp ones?(out), do: near?(sums(out), 1, 1.0e-3)
  defp sums(out), do: Nx.sum(out, axes: [1])

  defp near?(t, value, off),
    do:
      t
      |> Nx.subtract(value)
      |> Nx.abs()
      |> Nx.less_equal(off)
      |> Nx.all()
      |> Nx.to_number() == 1

  @doc false
  # Is this output probabilities already? With several columns, rows that add up to 1.
  def probs?(:probs, _, _), do: true
  def probs?(:logits, _, _), do: false
  def probs?(:auto, out, false), do: in_unit?(out)

  def probs?(:auto, out, true), do: in_unit?(out) and ones?(out)

  # Infinite scores (a forbidden move) and NaN come as atoms, larger than any number.
  defp in_unit?(t) do
    {lo, hi} = {Nx.to_number(Nx.reduce_min(t)), Nx.to_number(Nx.reduce_max(t))}
    is_number(lo) and is_number(hi) and lo >= 0 and hi <= 1
  end
end
