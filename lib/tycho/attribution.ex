defmodule Tycho.Attribution do
  # Axon is optional: these calls are only made with an Axon model.
  @compile {:no_warn_undefined,
            [
              Axon,
              Polaris.Optimizers,
              {Tycho.Topology, :named_nodes, 1},
              {Tycho.Topology, :from_axon, 1}
            ]}

  @moduledoc """
  Which inputs pushed one prediction: an attribution per input value, for one example
  and one class.

  > #### Experimental {: .warning}
  >
  > Its functions and options may still change in a 0.x version.

      explain = Tycho.Attribution.explainer(model)
      result = explain.(params, x[3..3], class: 7, method: :integrated)
      result.attribution   # the shape of the example: above 0 where it pushed toward 7

  Methods:

    * `:gradient`: `∂f/∂x`, the saliency map (Simonyan et al., 2014): how much the class
      score would change if one input moved a little. Cheap, noisy, and blind to inputs
      that matter but sit where the network is flat.
    * `:gradient_x_input`: the gradient times the input: the first-order share of each
      input in the score, relative to an input of zero.
    * `:integrated` (default): integrated gradients (Sundararajan et al., 2017): the
      gradient averaged along the straight path from a baseline to the example, times
      the difference. The attributions add up to `f(x) − f(baseline)` (*completeness*),
      which `result.check` reports, so they can be read as a split of the change in the
      score among the inputs.
    * `:occlusion`: each input taken out in turn (the baseline in its place) and how much the
      prediction moves. No gradient, so it is the one for the words of a text, where it is the
      default. `result.without` has the probability of the class without each input.

  `f` is the score of the class *before* the final softmax or sigmoid (the logits), when
  the model ends with one: probabilities saturate near 0 and 1, and their gradient
  vanishes there even when the inputs matter. `output: :probabilities` uses the model's
  output as it is.

  Works with Axon models (anything `Nx.Defn.grad` can go through: dense, convolutions,
  normalization...) and `Tycho.Topology`.

  ## The words of a text

  They are ids looked up in an embedding. Between word 12 and word 13 there is nothing, so
  there is no gradient either: such a model is explained by `:occlusion`, the others raise.
  Each word is replaced by the padding, 0 (another id with `baseline:`, that of an unknown
  word for instance), all the copies of the sentence in a batch:

      r = Tycho.Attribution.explainer(model).(params, x[3..3], class: 1)
      r.attribution   # {words}: above 0, the word spoke for class 1
      r.without       # {words}: the probability of class 1 without each one

  The words are told one at a time: two that say the same ("great" and "wonderful") cover for
  each other, and each one alone seems to weigh little.

  The attribution is in log-odds of the class, `log(p / (1 - p))`, which do not flatten near 0
  and 1 as probabilities do: 1 multiplies the odds by 2.7. With `output: :probabilities` it is
  in probability.

  ## A model that predicts a number

  With `task: :regression` the output itself is explained: `score` is the prediction,
  `baseline_score` what it would be for the baseline, and the attributions are in the units
  the model is trained on. There are no classes: `class` and `probabilities` are `nil`, and
  `without` has the prediction without each input. Of several outputs, `output: 2` explains
  the third:

      r = Tycho.Attribution.explainer(model, task: :regression).(params, x[3..3], [])

  ## Ids that are not words

  A user and a movie have no padding: "without the user" is not the user 0, but any user. As
  `baseline:` give rows of `x` (`{rows, ...}`, 64 say): `:occlusion` then puts in the place of
  each input the one of each of those rows in turn, and tells the average.

      explain.(params, x[3..3], baseline: x[0..63])

  ## Options of the explainer's function

    * `:class`: the class to explain (default: the predicted one); for a single output,
      0 or 1;
    * `:method`: as above;
    * `:baseline`: `:zeros` (default), a number, a tensor of the example's shape, or rows of
      `x` (see above): where the
      path of `:integrated` starts, or what `:occlusion` puts in the place of an input. It
      should be an example with nothing to say: a black image is one, and so are zeros when
      the features are standardized, but nobody has an age and an income of 0. For features
      in their own units, give the mean of each (`Nx.mean(x, axes: [0])`);
    * `:steps`: points along the path for `:integrated` (default 32).

  ## Result

  `%{attribution, class, method, score, baseline_score, check, probabilities, without}`:
  `attribution` has the shape of the example (without the batch axis), `score` and
  `baseline_score` are `f(x)` and `f(baseline)`, `check` is the sum of the attributions
  for `:integrated` (close to `score − baseline_score`; `nil` otherwise),
  `probabilities` is the model's prediction for the example, and `without`, for `:occlusion`,
  has the probability of the class without each input (`nil` otherwise; NaN, with a weight of
  0, where the model has no answer without it, as an average over the words of a text of one).
  """

  alias Tycho.Predict

  @squash [:softmax, :sigmoid, :log_softmax, :hard_sigmoid]

  @doc """
  `fn params, example, opts -> result end` for `model` (see the moduledoc). `example` is
  one row with its batch axis (`x[i..i]`). Options: `output: :logits` (default) or
  `:probabilities`; `task: :regression` for a model that predicts a number, with the index of
  an output as `output:` when it gives several.

  `model` can also be a function, `fn params, x -> scores end`, of what Nx can derive
  (`Axon.predict/3` is). What it returns is what is explained, so have it return scores
  rather than probabilities, with `-infinity` for an answer that is not allowed. A function
  that takes the index of each row, `fn params, x, rows -> scores end`, needs `row: i` among
  the options of each call.
  """
  def explainer(model, opts \\ []) do
    Tycho.Args.options!(opts, [:output, :task], "Tycho.Attribution.explainer/2")
    ids? = embeds?(model)
    {output, column} = output!(Keyword.get(opts, :task, :classification), opts[:output])
    compiled = compiled(model, output)

    kind =
      cond do
        column -> :number
        output == :probabilities -> :given
        true -> kind(model)
      end

    prepare =
      if is_struct(model, Axon), do: &Predict.model_state/1, else: &Tycho.Landscape.data/1

    explain = fn params, example, opts ->
      Tycho.Args.options!(opts, ~w(baseline class method row steps)a, "Tycho.Attribution")
      method = Keyword.get(opts, :method, if(ids?, do: :occlusion, else: :integrated))
      if ids?, do: differentiable!(method)

      steps!(Keyword.get(opts, :steps, 32))
      params = prepare.(params)
      finite!(example, "the example")
      # An id stays an id: only what is derived has to be a float.
      x = if method == :occlusion, do: example, else: Nx.as_type(example, :f32)
      {score, gradient, probabilities} = compiled.(opts[:row])
      probs = if !column, do: params |> probabilities.(x) |> Nx.to_flat_list()
      if probs && Enum.any?(probs, &(not is_float(&1))), do: no_answer!(params)

      class =
        case Keyword.get(opts, :class) do
          _ when column != nil -> column
          nil -> probs |> Enum.with_index() |> Enum.max_by(&elem(&1, 0)) |> elem(1)
          c -> class!(c, length(probs))
        end

      base = baseline(x, Keyword.get(opts, :baseline, :zeros))
      finite!(base, "the baseline")

      if method != :occlusion and Nx.axis_size(base, 0) > 1,
        do: raise(ArgumentError, "baseline: several rows are for method: :occlusion")

      if method == :occlusion do
        params
        |> occluded(x, base, class, score, kind)
        |> Map.merge(%{check: nil})
      else
        params
        |> derived(x, base, class, {score, gradient}, method, Keyword.put(opts, :kind, kind))
        |> Map.merge(%{without: nil})
      end
      |> Map.merge(%{
        class: if(!column, do: class),
        method: method,
        probabilities: probs
      })
      |> answered!(params)
    end

    if is_function(model),
      do: fn params, example, opts -> of_ids(fn -> explain.(params, example, opts) end) end,
      else: explain
  end

  # That a function looks its rows up in an embedding is known when it is given one that is
  # no id: what is derived takes floats.
  defp of_ids(explain) do
    explain.()
  rescue
    e ->
      if Exception.message(e) =~ "indices must be an integer tensor" do
        reraise ArgumentError,
                [
                  message:
                    "the function looks its rows up in an embedding: x holds ids, and the " <>
                      "gradient by an id does not exist. method: :occlusion takes each one out " <>
                      "in turn, with other rows in its place: baseline: :rows in " <>
                      "Tycho.Kino.Attribution, or some rows of x"
                ],
                __STACKTRACE__
      else
        reraise e, __STACKTRACE__
      end
  end

  # The example and the baseline are numbers, so where there is none the weights are to blame.
  defp answered!(%{score: score} = result, params) do
    cond do
      not is_float(score) ->
        no_answer!(params)

      # nil: taking out every word leaves no answer, which is said so.
      result.baseline_score != nil and not is_float(result.baseline_score) ->
        raise ArgumentError, "the model gives no number for the baseline (NaN or infinity)"

      result.check != nil and not is_float(result.check) ->
        raise ArgumentError,
              "the attributions are not all numbers: along the path from the baseline the " <>
                "scores overflow (the weights are very large)"

      true ->
        result
    end
  end

  defp no_answer!(params) do
    raise ArgumentError,
          if(finite?(params),
            do: "the model gives no number for this example (NaN or infinity)",
            else: "the weights are not all numbers (NaN or infinity): the training diverged"
          )
  end

  defp finite?(%Nx.Tensor{} = t) do
    Nx.Type.integer?(Nx.type(t)) or
      t |> Nx.is_nan() |> Nx.logical_or(Nx.is_infinity(t)) |> Nx.any() |> Nx.to_number() == 0
  end

  defp finite?(%{} = map) when not is_struct(map),
    do: map |> Map.values() |> Enum.all?(&finite?/1)

  defp finite?(%{data: data}), do: finite?(data)
  defp finite?(_), do: true

  defp finite!(t, what) do
    unless finite?(t),
      do: raise(ArgumentError, "#{what} is not all numbers (NaN or infinity)")
  end

  defp steps!(n) when is_integer(n) and n > 0, do: n

  defp steps!(other),
    do: raise(ArgumentError, "steps: must be a positive integer, got: #{inspect(other)}")

  # A single output says one of two classes.
  defp class!(c, k) when is_integer(c) and c >= 0 and c < max(k, 2), do: c

  defp class!(c, k) do
    raise ArgumentError,
          "class: #{inspect(c)}, but the model has #{max(k, 2)} classes (0 to #{max(k, 2) - 1})"
  end

  # What is explained, and the column of the output when it is a number.
  defp output!(:regression, nil), do: {:probabilities, 0}
  defp output!(:regression, i) when is_integer(i) and i >= 0, do: {:probabilities, i}

  defp output!(:classification, output) when output in [nil, :logits, :probabilities],
    do: {output || :logits, nil}

  defp output!(task, _) when task not in [:classification, :regression],
    do:
      raise(
        ArgumentError,
        "task must be :classification or :regression, got: #{inspect(task)}"
      )

  defp output!(:regression, other),
    do:
      raise(
        ArgumentError,
        "output: with task: :regression, the index of an output, got: #{inspect(other)}"
      )

  defp output!(_, other),
    do: raise(ArgumentError, "output must be :logits or :probabilities, got: #{inspect(other)}")

  defp derived(params, x, base, class, {score, gradient}, method, opts) do
    own = score.(params, x)
    single = Nx.axis_size(own, 1) == 1 and opts[:kind] != :number

    # A single output is the score of class 1; class 0 is its opposite.
    {column, sign} = if single, do: {0, if(class == 0, do: -1.0, else: 1.0)}, else: {class, 1.0}
    onehot = Nx.multiply(Nx.equal(Nx.iota({1, Nx.axis_size(own, 1)}), column), sign)
    value = fn t -> t |> chosen(onehot) |> Nx.sum() |> Nx.to_number() end

    {attribution, check} =
      case method do
        :gradient ->
          {gradient.(params, x, onehot), nil}

        :gradient_x_input ->
          {Nx.multiply(gradient.(params, x, onehot), x), nil}

        :integrated ->
          steps = Keyword.get(opts, :steps, 32)
          # Midpoints of `steps` equal segments of the path: one batch, one gradient.
          alphas = Nx.divide(Nx.add(Nx.iota({steps}), 0.5), steps)
          shape = Tuple.duplicate(1, Nx.rank(x) - 1)
          alphas = Nx.reshape(alphas, Tuple.insert_at(shape, 0, steps))
          path = Nx.add(base, Nx.multiply(alphas, Nx.subtract(x, base)))
          grads = gradient.(params, path, onehot)
          average = Nx.mean(grads, axes: [0], keep_axes: true)
          ig = Nx.multiply(average, Nx.subtract(x, base))
          {ig, ig |> Nx.sum() |> Nx.to_number()}

        other ->
          raise ArgumentError,
                "unknown method #{inspect(other)}, use :gradient, :gradient_x_input, " <>
                  ":integrated or :occlusion"
      end

    %{
      attribution: Nx.squeeze(attribution, axes: [0]),
      score: value.(own),
      baseline_score: params |> score.(base) |> value.(),
      check: check
    }
  end

  ## Taking the inputs out, one at a time

  @copies 64
  @itself -1
  @nothing -2

  # The baseline takes the place of the input (of a word, the padding does). Cutting the word
  # out and moving up the rest would be closer to a sentence someone wrote, but it also moves
  # every word after it: on the sentences of SST-2 the weights then agreed less with what each
  # word says over the training set (correlation 0.32 against 0.39 in an LSTM, 0.51 against
  # 0.55 in a convolution, the same 0.91 in a mean of embeddings).
  defp occluded(params, x, base, class, score, kind) do
    if Nx.axis_size(base, 0) > 1,
      do: replaced(params, x, base, class, score, kind),
      else: taken_out(params, x, base, class, score, kind)
  end

  # Each input replaced by the one of each of several rows: the average over them.
  defp replaced(params, x, rows, class, score, kind) do
    shape = Nx.shape(x)
    width = Tuple.product(shape)
    size = Nx.axis_size(rows, 0)
    # Ids stay ids.
    [x, rows] = for t <- [x, Nx.as_type(rows, Nx.type(x))], do: Nx.reshape(t, {:auto, width})

    tell = fn rows ->
      params |> score.(Nx.reshape(rows, put_elem(shape, 0, size))) |> told(class, kind)
    end

    own = Nx.broadcast(x, {size, width}) |> tell.() |> hd()
    none = rows |> tell.() |> average(kind)

    without =
      for i <- 0..(width - 1) do
        here = Nx.equal(Nx.iota({size, width}, axis: 1), i)
        here |> Nx.select(rows, x) |> tell.() |> average(kind)
      end

    row = fn values ->
      values |> Nx.tensor(type: :f32) |> Nx.reshape(Tuple.delete_at(shape, 0))
    end

    %{
      attribution: row.(for(w <- without, do: if(own && w, do: own - w, else: 0.0))),
      without: row.(Enum.map(without, &shown(&1, kind))),
      score: own,
      baseline_score: none
    }
  end

  # Of log-odds, those of the average probability.
  defp average(values, kind) do
    case Enum.reject(values, &is_nil/1) do
      [] ->
        nil

      values when kind in [:given, :number] ->
        Enum.sum(values) / length(values)

      values ->
        p = Enum.sum(Enum.map(values, &shown(&1, kind))) / length(values)
        p = min(max(p, 1.0e-12), 1 - 1.0e-12)
        :math.log(p / (1 - p))
    end
  end

  # As the reader wants it: a probability, or the output as it is.
  defp shown(nil, _kind), do: :nan
  defp shown(v, kind) when kind in [:given, :number], do: v
  defp shown(v, _kind), do: 1 / (1 + :math.exp(-max(min(v, 700.0), -700.0)))

  defp taken_out(params, x, base, class, score, kind) do
    width = x |> Nx.shape() |> Tuple.product()
    [flat, flat_base] = for t <- [x, Nx.as_type(base, Nx.type(x))], do: Nx.reshape(t, {1, width})

    # What is already the baseline has nothing to take out: the padding of a short text.
    out =
      for {1, i} <- flat |> Nx.not_equal(flat_base) |> Nx.to_flat_list() |> Enum.with_index(),
          do: i

    size = min(@copies, width + 2)

    [own, none | each] =
      [@itself, @nothing | out]
      |> Enum.chunk_every(size, size, List.duplicate(@itself, size))
      |> Enum.map(fn taken ->
        taken = Nx.tensor(taken, type: :s64) |> Nx.new_axis(1)
        # (Nx before 1.0 does not broadcast the condition of a select.)
        each? = Nx.equal(taken, Nx.iota({size, width}, axis: 1))
        out? = Nx.logical_or(each?, Nx.equal(taken, @nothing))
        copies = out? |> Nx.select(flat_base, flat) |> Nx.reshape(put_elem(Nx.shape(x), 0, size))
        score.(params, copies)
      end)
      |> Nx.concatenate()
      |> Nx.slice_along_axis(0, length(out) + 2)
      |> told(class, kind)

    without = out |> Enum.zip(each) |> Map.new()
    shape = x |> Nx.shape() |> Tuple.delete_at(0)
    row = fn f -> 0..(width - 1) |> Enum.map(f) |> Nx.tensor(type: :f32) |> Nx.reshape(shape) end

    %{
      attribution: row.(&if(own && without[&1], do: own - without[&1], else: 0.0)),
      without: row.(&shown(Map.get(without, &1, own), kind)),
      score: own,
      baseline_score: none
    }
  end

  # What the model says of the class in each row: its log-odds, or the output as it is; nil
  # when that is NaN, as an average over no word is.
  defp told(out, class, kind) do
    out = Nx.as_type(out, :f32)
    nan = out |> Nx.is_nan() |> Nx.any(axes: [1]) |> Nx.to_flat_list()
    single = Nx.axis_size(out, 1) == 1

    # Probabilities or scores: the answers tell, all of them together.
    probs? =
      case for {0, i} <- Enum.with_index(nan), do: i do
        rows when rows != [] and kind == :auto ->
          Predict.probs?(:auto, Nx.take(out, Nx.tensor(rows)), not single)

        _ ->
          false
      end

    cond do
      kind == :number ->
        out[[.., class]]

      kind == :given and single and class == 0 ->
        Nx.subtract(1, out[[.., 0]])

      kind == :given ->
        out[[.., if(single, do: 0, else: class)]]

      single ->
        z = if probs?, do: Nx.subtract(logs(out), logs(Nx.subtract(1, out))), else: out
        Nx.multiply(z[[.., 0]], if(class == 0, do: -1, else: 1))

      true ->
        z = if probs?, do: logs(out), else: out
        # An answer that is not allowed has a score of minus infinity.
        z = Nx.clip(z, -1.0e6, 1.0e6)
        mine = Nx.equal(Nx.iota(Nx.shape(z), axis: 1), class)
        others = Nx.select(mine, -1.0e6, z) |> Nx.logsumexp(axes: [1])
        Nx.subtract(z[[.., class]], others)
    end
    |> Nx.to_flat_list()
    |> Enum.zip_with(nan, &if(&2 == 1, do: nil, else: &1))
  end

  defp logs(p), do: Nx.log(Nx.max(p, 1.0e-30))

  # Whether `scores/2` gives logits for sure, or the values have to tell.
  defp kind(fun) when is_function(fun), do: :auto

  defp kind(%{__struct__: Axon, output: id, nodes: nodes}) do
    if nodes[id].op_name in (@squash ++ [:dense, :linear, :bias, :conv]), do: :logits, else: :auto
  end

  defp kind(_topology), do: :logits

  @doc false
  # Does the model look its input up in an embedding?
  def embeds?(%{__struct__: Axon, nodes: nodes}),
    do: Enum.any?(nodes, fn {_id, node} -> node.op_name == :embedding end)

  def embeds?(_), do: false

  defp differentiable!(:occlusion), do: :ok

  defp differentiable!(method) do
    raise ArgumentError,
          "this model looks its input up in an embedding: x holds ids, and the gradient by an " <>
            "id does not exist, so there is no #{inspect(method)}. method: :occlusion (the " <>
            "default here) takes each one out in turn"
  end

  # ∂/∂x of Σ (scores(x) · onehot), summed over the batch: each row's own gradient.
  defp gradient(scores, params, x, onehot) do
    Nx.Defn.grad(x, fn x -> params |> scores.(x) |> chosen(onehot) |> Nx.sum() end)
  end

  # The score explained, the others left out: one of them may be infinite (an answer that
  # is not allowed), and infinity times 0 is not 0.
  defp chosen(t, onehot) do
    asked = onehot |> Nx.not_equal(0) |> Nx.broadcast(Nx.shape(t))
    Nx.select(asked, t, 0.0) |> Nx.multiply(onehot)
  end

  # `fn row -> {score, gradient, probabilities} end`. Compiled once, but for a function that
  # asks for the index of the row: it looks things up with it (what is allowed there), which
  # Nx does with a tensor at hand and not with a symbol of what is being compiled, as any
  # tensor made here would be without saying its backend.
  defp compiled(fun, _output) when is_function(fun, 3) do
    raw = Predict.raw(fun)

    fn
      nil ->
        raise ArgumentError, "the function takes the index of the row: say it with row:"

      row ->
        at = fn params, x ->
          rows = List.duplicate(row, Nx.axis_size(x, 0))
          raw.(params, x, Nx.tensor(rows, type: :s64, backend: Nx.BinaryBackend))
        end

        compiled(at, :logits).(row)
    end
  end

  defp compiled(model, output) do
    scores = scores(model, output)

    parts =
      {timed(Nx.Defn.jit(fn params, x -> scores.(params, x) end)),
       timed(Nx.Defn.jit(&gradient(scores, &1, &2, &3))), Predict.build(model)}

    fn _row -> parts end
  end

  defp timed(fun) when is_function(fun, 2),
    do: fn a, b -> Tycho.Busy.run(fn -> fun.(a, b) end) end

  defp timed(fun), do: fn a, b, c -> Tycho.Busy.run(fn -> fun.(a, b, c) end) end

  defp baseline(x, :zeros), do: Nx.broadcast(0.0, Nx.shape(x))
  defp baseline(x, n) when is_number(n), do: Nx.broadcast(n * 1.0, Nx.shape(x))

  defp baseline(x, %Nx.Tensor{} = t) do
    t = Nx.as_type(t, :f32)
    t = if Nx.rank(t) == Nx.rank(x) - 1, do: Nx.new_axis(t, 0), else: t
    one = x |> Nx.shape() |> Tuple.delete_at(0)

    cond do
      Nx.rank(t) != Nx.rank(x) or Tuple.delete_at(Nx.shape(t), 0) != one ->
        raise ArgumentError,
              "baseline: has the shape #{inspect(Nx.shape(t))}, and an example " <>
                "#{inspect(one)}: give one of its shape, or rows of x"

      # Several rows stay as they are.
      Nx.axis_size(t, 0) > 1 ->
        t

      true ->
        Nx.broadcast(t, Nx.shape(x))
    end
  end

  defp baseline(_x, other) do
    raise ArgumentError,
          "baseline: must be :zeros, a number, a tensor of the example's shape or rows of x, " <>
            "got: #{inspect(other)}"
  end

  @doc false
  # Returns `fn params, x -> scores end`, traceable by Nx.Defn. With `output: :logits`
  # the scores are taken before a final softmax or sigmoid.
  def scores(fun, _output) when is_function(fun, 2),
    do: fn params, x -> params |> fun.(x) |> flat() end

  def scores(%{input: %{units: _}, layers: layers} = topology, output) do
    last = List.last(layers)

    topology =
      if output == :logits and last.activation in ~w(softmax sigmoid),
        do: %{topology | layers: List.replace_at(layers, -1, %{last | activation: "linear"})},
        else: topology

    fn params, x -> topology |> Tycho.Topology.forward(params, x) |> List.last() end
  end

  def scores(%{__struct__: Axon} = model, output) do
    model = if output == :logits, do: logits(model), else: model
    {_init, predict} = Axon.build(model, mode: :inference)

    fn params, x -> params |> predict.(x) |> flat() end
  end

  defp flat(out), do: Nx.reshape(out, {Nx.axis_size(out, 0), :auto})

  # The node before a final squashing activation (a separate node in Axon, also when
  # given as `activation:` to a layer).
  defp logits(%{__struct__: Axon, output: id, nodes: nodes} = model) do
    case nodes[id] do
      %{op_name: op, parent: [parent]} when op in @squash -> %{model | output: parent}
      _ -> model
    end
  end
end
