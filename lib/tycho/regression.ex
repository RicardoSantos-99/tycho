defmodule Tycho.Regression do
  @moduledoc """
  When the target is a number: how far the predictions are, where, and which examples
  the model gets most wrong.

      tracker = Tycho.Regression.track(model, x_val, y_val)
      # ... train, with Tycho.Axon.attach/2 ...
      result = Tycho.Regression.result(tracker)
      result.metrics        # R², RMSE, MAE, bias, max error, per epoch
      result.worst          # the largest errors at the end
      result.growing        # errors that grew across the epochs
      result.findings       # what stands out, in words

      # after training, on predictions you have
      state = Tycho.Axon.model_state(trained)   # trained: what Axon.Loop.run/4 returned
      Tycho.Regression.find(Axon.predict(model, state, x_test), y_test, x_test).findings

  `Tycho.Kino.Regression` draws the same, live: predicted × actual, the residuals
  against the prediction and against each feature, their histogram, by epoch.

  ## Residuals

  A residual is the prediction minus the target: positive when the model says too
  much. Good residuals are small, centered on zero (no bias) and without structure: no
  trend against the prediction (a model too simple, or a target that should have been
  transformed), no funnel (an error that grows with the value: a log of the target
  often helps), no pattern against a feature (something the model has not captured).

  ## Findings

  The same, in words, each with the numbers it comes from and what to try:

    * `bias`: too much or too little on average, by 30% of the RMSE or more, or by 10% of the
      mean of a target that is never negative. With `:inverse` it
      tells whether the model is off, or only undoing the transformation is (the average of a
      log turned back is not the average);
    * `holds_back`, `goes_too_far`: the highest predictions are too low and the lowest too
      high, or the opposite; `bends`: an error that depends on the prediction some other way;
    * `feature_pattern`: the errors follow a feature of `x` (a table of up to 200 columns), by
      5% of their variance or more: where it says too much and where too little. Unlike
      `Tycho.Slices`, which finds where the errors are large, this is about their sign;
    * `funnel`: the error grows with the prediction, 2.5 times from its lowest third to its
      highest;
    * `larger_where`: the error is 2.5 times larger, or more, in a part of the examples (by a
      feature, or by the prediction some other way) than in the others, whatever its sign;
    * `few_hold_it`: 1% of the examples have 40% of the squared error;
    * `at_the_cap`: many targets are exactly the largest (or the smallest) value, as when all
      above a limit is written down as the limit, and have much more than their share of the
      squared error;
    * `below_zero`: negative predictions for a target that never is;
    * `error_rose`: the RMSE was clearly lower at an earlier epoch (as `info`, when a few
      examples make the rise and chance could do as much with this many);
    * `one_output`: the model gives several numbers a row and nobody said which to look at
      (`:output`): which one this is, and how well the others are predicted (a `warning` when
      one of them is no better than always saying the average and the one looked at is);
    * `no_better`: an R² under 0.05: always saying the average would do as well, or almost (as
      `info`, when it is better by more than chance or there are too few examples to tell);
    * `yes_or_no`: the targets are only 0 and 1. They look like labels, and `funnel`,
      `larger_where`, `few_hold_it`, `at_the_cap` and `below_zero` are not looked for;
    * `sound`: none of these, or (as `info`) too few examples, under 50, to look for patterns, or
      an R² under 0.3.

  Of a model with several outputs, each finding starts with the one it is about ("Output 5: ...").

  `bias`, the patterns, `funnel` and `larger_where` also have to be more than chance would do with this many
  examples. While it trains, they are reported to `Tycho.Diagnosis` from the third epoch on:
  before that every model is off.

  ## Examples

    * **worst**: the largest errors at the last epoch;
    * **growing**: examples whose error grew since the model as a whole was at its best:
      their mean error over the last fifth of the epochs is above their mean error over as
      many epochs where the RMSE was lowest, by more than a fifth of the target's standard
      deviation and by half again (means, so that the jitter from one epoch to the next does
      not count). Many of them while the training loss still falls is what overfitting looks
      like, example by example (in 953 trainings on public data, a median of 0.1% of the
      examples when the RMSE ended within 2% of its best, and of 8% when it had risen by 10%
      or more).

  ## Options

  Of `track/4`, `find/4` and `Tycho.Kino.Regression.new/4`:

    * `:features`: names for the columns of `x`, for the findings; `:categories`: those whose
      numbers stand for names (`%{"season" => ["winter", "spring"]}`);
    * `:samples`: how many rows of `x` are followed (default 1000), evenly spaced (not of
      `find/4`, which takes them all);
    * `:output`: which column of the model's output (and of `y`) is the target, when
      there are several (default 0, the first). One is looked at in detail, and the R² of each
      is in the metrics, as `:r2_by_output`: of a forecast of the next 24 hours, one for each
      hour ahead (`Tycho.Forecast` is for those);
    * `:inverse`: a function applied to the predictions and the targets before
      anything is measured, to undo a transformation of the target
      (`&Nx.exp/1` for a log, `&Nx.add(Nx.multiply(&1, sd), mean)` for a standardized
      target): the residuals are then in the target's own units;
    * `:run`: only follow this run; `:id`: the listener id (not of `find/4`).
  """

  alias Tycho.Residuals

  defmodule Tracker do
    @moduledoc false
    defstruct [:agent, :id, :targets, :indices, :setup]
  end

  @growth_share 0.2
  @growth_ratio 1.5
  @listed 25

  @doc false
  def predictor(model, opts \\ [], rows \\ nil) do
    run = Tycho.Predict.run(model, rows)
    output = Keyword.get(opts, :output, 0)
    inverse = Keyword.get(opts, :inverse)

    fn params, x ->
      params
      |> run.(x)
      |> column(output, "the model's output")
      |> transform(inverse)
      |> Nx.to_flat_list()
    end
  end

  # Of several numbers a row, what they all are: the R² of each is told with the one looked at.
  defp several(%Nx.Tensor{} = y, opts) do
    {n, size} = {Nx.axis_size(y, 0), Nx.size(y)}

    if size > n and not Tycho.Args.positions?(Nx.shape(y)) do
      own = y |> Nx.as_type(:f32) |> Nx.reshape({n, :auto})

      %{
        index: Keyword.get(opts, :output, 0),
        of: Nx.axis_size(own, 1),
        asked?: opts[:output] != nil,
        targets: columns(own, opts[:inverse])
      }
    end
  end

  # Each by itself: an inverse may be of the rows (what was taken from each).
  defp columns(t, inverse) do
    for j <- 0..(Nx.axis_size(t, 1) - 1),
        do: t[[.., j]] |> transform(inverse) |> Nx.to_flat_list()
  end

  # `out` may have another number of columns than y (its first ones are then the answers).
  defp by_output(_out, %{several: nil}, _inverse), do: %{}

  defp by_output(out, %{several: %{of: k, targets: targets}}, inverse) do
    out = Nx.as_type(out, :f32)
    out = Nx.reshape(out, {Nx.axis_size(out, 0), :auto})

    if Nx.axis_size(out, 1) == k do
      %{r2_by_output: out |> columns(inverse) |> Enum.zip_with(targets, &r2/2)}
    else
      %{}
    end
  end

  # (The targets looked at are all numbers; those of another output may not be.)
  defp r2(predictions, targets),
    do: if(Enum.all?(targets, &is_number/1), do: metrics(predictions, targets).r2)

  @doc false
  # `fn params, x -> observation end`: the predictions, also in the units the model is
  # trained on when `:inverse` undoes them, and the metrics.
  def observer(model, setup, opts, rows) do
    run = Tycho.Predict.run(model, rows)
    fn params, x -> params |> run.(x) |> observed(setup, opts, "the model's output") end
  end

  defp observed(out, setup, opts, what) do
    inverse = opts[:inverse]
    y = Nx.tensor(setup[:raw_targets] || setup.targets)
    if setup.several == nil, do: one_number!(div(Nx.size(out), Nx.axis_size(out, 0)), y, opts)

    seen =
      out
      |> column(Keyword.get(opts, :output, 0), what)
      |> Nx.to_flat_list()
      |> observation(setup, inverse)

    Map.update!(seen, :metrics, &Map.merge(&1, by_output(out, setup, inverse)))
  end

  defp observation(raw, setup, nil), do: observe(raw, setup.targets)

  defp observation(raw, setup, inverse) do
    # Numbers that are not finite come as atoms, and say so after the inverse as well.
    own =
      if Enum.all?(raw, &is_number/1),
        do: raw |> Nx.tensor(type: :f32) |> transform(inverse) |> Nx.to_flat_list(),
        else: raw

    own |> observe(setup.targets) |> Map.put(:raw, raw)
  end

  @doc false
  def targets!(y, opts \\ []) do
    one_answer!(y, opts, "Tycho.Regression")

    y
    |> column(Keyword.get(opts, :output, 0), "y")
    |> transform(Keyword.get(opts, :inverse))
    |> Nx.to_flat_list()
    |> Enum.map(fn
      v when is_number(v) ->
        v * 1.0

      v ->
        raise ArgumentError,
              "the target must be finite numbers, got: #{inspect(v)}" <>
                if(opts[:inverse],
                  do:
                    " after inverse:, which is applied to the target too: give it as the model " <>
                      "was trained on it (its log, for inverse: &Nx.exp/1)",
                  else: ""
                )
    end)
  end

  # Of several numbers a row the first is measured, and of a picture that is its corner: only
  # when it is asked for.
  defp one_answer!(y, opts, who) do
    if opts[:output] == nil, do: Tycho.Args.one_answer!(Nx.shape(y), who, "y has shape")
  end

  @doc false
  # A classifier, with the index of each class as `y`: the probability of class 0 would be
  # compared with the number of the class. `k` is how many numbers the model gives for each row
  # (nil: not known before it runs), of which the first is looked at when `:output` is not given.
  def one_number!(k, y, opts, who \\ "Tycho.Regression") do
    if is_integer(k) and opts[:output] == nil and index?(y, k) do
      raise ArgumentError,
            "#{who}: the model gives #{k} numbers for each row, and y has a whole number from 0 " <>
              "to #{k - 1}: the class of each row? A class is not a number to predict: see " <>
              "Tycho.Kino.Confusion, Tycho.Kino.Calibration and Tycho.Kino.Slices. If it is one, " <>
              "output: 0 says that it is the first that the model gives"
    end

    :ok
  end

  @doc false
  # Whether `y` has, for each row, one of `k` numbers from 0.
  def index?(y, k) do
    k > 1 and Nx.size(y) == Nx.axis_size(y, 0) and
      (
        whole = y |> Nx.equal(Nx.floor(y)) |> Nx.logical_and(Nx.greater_equal(y, 0))
        whole |> Nx.logical_and(Nx.less(y, k)) |> Nx.all() |> Nx.to_number() == 1
      )
  end

  defp column(t, output, what) do
    t = Nx.as_type(t, :f32)
    n = Nx.axis_size(t, 0)
    t = Nx.reshape(t, {n, :auto})
    k = Nx.axis_size(t, 1)

    unless is_integer(output) and output >= 0 and output < k,
      do:
        raise(
          ArgumentError,
          "#{what} has #{k} column#{if k == 1, do: "", else: "s"}, there is no output #{inspect(output)}"
        )

    t[[.., output]]
  end

  defp transform(t, nil), do: t

  defp transform(t, fun) when is_function(fun, 1) do
    out =
      try do
        fun.(t)
      rescue
        e in ArgumentError ->
          reraise ArgumentError,
                  [
                    message:
                      "inverse: raised with the #{Nx.size(t)} values of one output, a tensor of shape " <>
                        "#{inspect(Nx.shape(t))}: #{Exception.message(e)}. With several numbers a " <>
                        "row it is given those of the one looked at (output:), so it takes the " <>
                        "mean and the deviation of that one: mean[0], and not the mean of each"
                  ],
                  __STACKTRACE__
      end

    unless is_struct(out, Nx.Tensor) and Nx.shape(out) == Nx.shape(t),
      do:
        raise(
          ArgumentError,
          "inverse: must give back a value for each value it is given (a tensor of shape " <>
            "#{inspect(Nx.shape(t))}), got: #{if is_struct(out, Nx.Tensor), do: "shape #{inspect(Nx.shape(out))}", else: inspect(out)}"
        )

    Nx.as_type(out, :f32)
  end

  defp transform(_t, fun),
    do:
      raise(
        ArgumentError,
        "inverse: must be a function of one tensor, such as &Nx.exp/1, got: #{inspect(fun)}"
      )

  @doc """
  The metrics of predictions against targets (two lists of numbers):
  `%{n, mse, rmse, mae, r2, bias, max_error}`. `bias` is the mean residual (prediction
  minus target); `r2` is 1 minus the squared error over the target's variance (`nil`
  when the target is constant). Predictions that are not finite numbers count as
  `:nan` and make every metric `nil`.
  """
  def metrics(predictions, targets) do
    for {given, what} <- [{predictions, "predictions"}, {targets, "targets"}],
        not is_list(given),
        do:
          raise(
            ArgumentError,
            "Tycho.Regression.metrics/2 takes two lists of numbers, and the #{what} are " <>
              "#{if is_struct(given, Nx.Tensor), do: "a tensor of shape #{inspect(Nx.shape(given))} (Nx.to_flat_list/1 gives the list; find/4 takes tensors)", else: inspect(given, limit: 5)}"
          )

    n = length(targets)

    if length(predictions) != n,
      do:
        raise(
          ArgumentError,
          "one prediction per target: got #{length(predictions)} and #{n} target#{if n == 1, do: "", else: "s"}"
        )

    if n == 0 or Enum.any?(predictions, &(not is_number(&1))) do
      %{n: n, mse: nil, rmse: nil, mae: nil, r2: nil, bias: nil, max_error: nil}
    else
      residuals = Enum.zip_with(predictions, targets, &(&1 - &2))
      sse = residuals |> Enum.map(&(&1 * &1)) |> Enum.sum()
      mean = Enum.sum(targets) / n
      sst = targets |> Enum.map(&((&1 - mean) ** 2)) |> Enum.sum()
      mse = sse / n

      %{
        n: n,
        mse: mse,
        rmse: :math.sqrt(mse),
        mae: (residuals |> Enum.map(&abs/1) |> Enum.sum()) / n,
        r2: if(sst > 0, do: 1 - sse / sst),
        bias: Enum.sum(residuals) / n,
        max_error: residuals |> Enum.map(&abs/1) |> Enum.max()
      }
    end
  end

  @doc """
  One epoch's observation: the predictions (a list) and their metrics against the
  targets, as `%{predictions, metrics}`.
  """
  def observe(predictions, targets),
    do: %{predictions: predictions, metrics: metrics(predictions, targets)}

  @doc """
  The analysis of observations (oldest first, each `observe/2`'s result with an
  `:epoch`), for the examples with these targets and original row indices:

      %{epochs, metrics, examples, worst, growing, growing_count, findings}

  `metrics` is one map per epoch (with its `:epoch`); each example is
  `%{index, target, prediction, residual, error, best_error, best_epoch, growth,
  grown_from, history}` (`error` is the absolute residual at the last epoch,
  `best_error` the smallest over the epochs, `growth` how much the error rose, from
  `grown_from` (see the moduledoc; `nil` with fewer than three epochs), `history` the
  prediction epoch by epoch). `worst` and `growing` are the original row indices of the examples
  in those lists, most telling first, and `findings` what stands out at the last epoch, each
  `%{id, level, title, detail}` and often a `hint`, most serious first (see the moduledoc).
  """
  def analyze(observations, targets, indices, opts \\ []) do
    listed = Keyword.get(opts, :listed, @listed)
    setup = opts[:setup] || Residuals.setup(targets, indices: indices)
    epochs = Enum.map(observations, &Map.get(&1, :epoch))
    metrics = Enum.map(observations, &Map.put(&1.metrics, :epoch, Map.get(&1, :epoch)))

    examples =
      case observations do
        [] ->
          []

        _ ->
          by_example =
            observations |> Enum.map(& &1.predictions) |> Enum.zip_with(& &1)

          errors =
            Enum.zip_with(targets, by_example, fn t, history ->
              Enum.map(history, &if(is_number(&1), do: abs(&1 - t)))
            end)

          best = best_window(errors)

          [targets, indices, by_example, errors]
          |> Enum.zip_with(fn [t, index, history, e] ->
            example(t, index, history, e, epochs, best)
          end)
      end

    std = spread(targets)
    finite = Enum.filter(examples, &is_number(&1.error))

    growing =
      finite
      |> Enum.filter(
        &(is_number(&1.growth) and &1.growth > @growth_share * std and
            &1.growth + &1.grown_from > @growth_ratio * &1.grown_from)
      )
      |> Enum.sort_by(&(-&1.growth))

    %{
      epochs: epochs,
      metrics: metrics,
      examples: examples,
      worst: finite |> Enum.sort_by(&(-&1.error)) |> Enum.take(listed) |> Enum.map(& &1.index),
      growing: growing |> Enum.take(listed) |> Enum.map(& &1.index),
      growing_count: length(growing),
      findings: Residuals.findings(observations, setup)
    }
  end

  defp example(target, index, history, errors, epochs, best) do
    last = List.last(history)

    {best_error, best_epoch} =
      errors
      |> Enum.zip(epochs)
      |> Enum.filter(&is_number(elem(&1, 0)))
      |> Enum.min_by(&elem(&1, 0), fn -> {nil, nil} end)

    error = List.last(errors)
    {growth, from} = growth(errors, best)

    %{
      index: index,
      target: target,
      prediction: last,
      residual: if(is_number(last), do: last - target),
      error: error,
      best_error: best_error,
      best_epoch: best_epoch,
      growth: growth,
      grown_from: from,
      history: history
    }
  end

  # How much the error rose: its mean over the last fifth of the epochs against its mean over
  # as many epochs where the model as a whole was at its best (from `best`). Means, so that the
  # jitter from epoch to epoch does not count as growth. Against each example's own lowest it
  # was mostly the first epochs, when a prediction near the average is right by chance for the
  # examples near it: in 680 trainings on public data whose RMSE ended within 2% of its best, a
  # median of 11% of the examples had "grown", and of 0.1% from here. {growth, that mean}, or
  # {nil, nil}.
  defp growth(errors, best) do
    t = length(errors)
    k = max(1, div(t, 5))

    if best == nil or Enum.any?(errors, &(not is_number(&1))) do
      {nil, nil}
    else
      recent = errors |> Enum.take(-k) |> Enum.sum() |> Kernel./(k)
      from = errors |> Enum.slice(best, k) |> Enum.sum() |> Kernel./(k)
      {recent - from, from}
    end
  end

  # The first of the k epochs (a fifth of them) before the last k where the RMSE of the
  # examples with an error at every epoch was lowest on average, or nil.
  defp best_window([]), do: nil

  defp best_window(errors) do
    t = errors |> hd() |> length()
    k = max(1, div(t, 5))
    finite = Enum.filter(errors, fn e -> Enum.all?(e, &is_number/1) end)

    if t < 2 * k + 1 or finite == [] do
      nil
    else
      rmse =
        finite
        |> Enum.zip_with(& &1)
        |> Enum.map(fn epoch ->
          :math.sqrt(Enum.sum(Enum.map(epoch, &(&1 * &1))) / length(epoch))
        end)

      0..(t - 2 * k)
      |> Enum.min_by(fn j -> rmse |> Enum.slice(j, k) |> Enum.sum() end)
    end
  end

  @doc false
  def spread([]), do: 0.0

  def spread(values) do
    n = length(values)
    mean = Enum.sum(values) / n
    :math.sqrt(Enum.sum(Enum.map(values, &((&1 - mean) ** 2))) / n)
  end

  ## Following a training without Kino

  @doc """
  Starts following the predictions on `x` against `y` during training: every epoch
  event with weights (see `Tycho.Axon.attach/2`) adds an observation; a `:start`
  event starts over. Returns a tracker for `result/1` and `stop/1`. Options: see the
  moduledoc.
  """
  def track(model, x, y, opts \\ []) do
    Tycho.Args.options!(
      opts,
      ~w(samples output inverse features categories id run)a,
      "Tycho.Regression.track/4"
    )

    {x, setup} = prepare!(model, x, y, opts)
    observe = observer(model, setup, opts, setup.indices)
    id = Keyword.get(opts, :id, {__MODULE__, make_ref()})
    {:ok, agent} = Agent.start(fn -> [] end)

    Tycho.listen(
      id,
      fn _measurements, meta ->
        case meta do
          %{type: :start} ->
            Tycho.Follow.start(id)
            Agent.update(agent, fn _ -> [] end)

          %{type: :epoch, params: params} when params != nil ->
            Tycho.Follow.epoch(id, "Tycho.Regression", meta, fn ->
              obs = params |> observe.(x) |> Map.put(:epoch, meta[:epoch])
              all = Agent.get_and_update(agent, &{Enum.reverse([obs | &1]), [obs | &1]})
              report(all, fn -> Residuals.findings(all, setup) end, meta[:run], id)
            end)

          _ ->
            :ok
        end
      end,
      Keyword.take(opts, [:run])
    )

    %Tracker{
      agent: agent,
      id: id,
      targets: setup.targets,
      indices: setup.indices,
      setup: setup
    }
  end

  @doc false
  # To the diagnosis of the run. In the first epochs every model is off: not a finding yet.
  def report(observations, findings, run, key) do
    if length(observations) >= 3 do
      epoch = List.last(observations)[:epoch]
      Tycho.Diagnosis.report(:regression, findings.(), run: run, epoch: epoch, key: key)
    end

    :ok
  end

  @doc false
  def prepare!(model, x, y, opts) do
    x = Tycho.Args.tensor!(x, "x")
    y = y |> Tycho.Args.tensor!("y") |> rows!()
    Tycho.Args.same_rows!(x, y)
    Tycho.Predict.check_input!(model, x)
    if opts[:output] == nil, do: Tycho.Predict.one_answer!(model, x, "Tycho.Regression")
    one_number!(Tycho.Predict.outputs(model, x), y, opts)
    names!(opts[:features], x)
    {[x, y], indices} = Tycho.Args.sample([x, y], Keyword.get(opts, :samples, 1000))
    {x, setup(y, x, opts, indices)}
  end

  defp setup(y, x, opts, indices) do
    Residuals.setup(targets!(y, opts),
      x: x,
      features: if(x, do: Tycho.Args.features(opts[:features], x), else: opts[:features]),
      categories: opts[:categories],
      indices: indices,
      raw_targets: if(opts[:inverse], do: targets!(y, Keyword.delete(opts, :inverse))),
      several: several(y, opts)
    )
  end

  defp rows!(y) do
    if Nx.rank(y) == 0 or Nx.axis_size(y, 0) == 0,
      do: raise(ArgumentError, "y has no rows: there is nothing to measure")

    y
  end

  defp names!(nil, _x), do: :ok

  defp names!(names, x) do
    names = Tycho.Args.names!(names, "features")

    width =
      if Nx.rank(x) == 1, do: 1, else: x |> Nx.shape() |> Tuple.delete_at(0) |> Tuple.product()

    if length(Tycho.Args.features(names, x)) != width,
      do: raise(ArgumentError, "features: needs #{width} names, got #{length(names)}")
  end

  @doc """
  The analysis of predictions you already have, as `result/1` gives it, of one epoch:
  `predictions` is the model's output (a tensor or a list) for the rows of `x`, and `y` the
  target. With `:inverse`, both are in the units the model is trained on. Without `x` (`nil`)
  the errors are not looked at by feature.

      state = Tycho.Axon.model_state(trained)   # trained: what Axon.Loop.run/4 returned
      Tycho.Regression.find(Axon.predict(model, state, x_test), y_test, x_test,
        features: names
      ).findings
  """
  def find(predictions, y, x \\ nil, opts \\ []) do
    Tycho.Args.options!(opts, ~w(output inverse features categories)a, "Tycho.Regression.find/4")
    predictions = Tycho.Args.tensor!(predictions, "predictions")
    y = y |> Tycho.Args.tensor!("y") |> rows!()
    x = x && Tycho.Args.tensor!(x, "x")
    Tycho.Args.same_rows!(predictions, y, {"the predictions", "y"})

    if opts[:output] == nil,
      do:
        Tycho.Args.one_answer!(
          Nx.shape(predictions),
          "Tycho.Regression",
          "the predictions have shape"
        )

    if x, do: Tycho.Args.same_rows!(x, y)
    if x, do: names!(opts[:features], x)

    indices = Enum.to_list(0..(Nx.axis_size(y, 0) - 1)//1)
    setup = setup(y, x, opts, indices)

    observation = observed(predictions, setup, opts, "the predictions")
    analyze([observation], setup.targets, indices, setup: setup)
  end

  @doc "The analysis so far (see `analyze/4`)."
  def result(%Tracker{} = tracker) do
    observations = tracker.agent |> Tycho.Follow.get(& &1, "Tycho.Regression") |> Enum.reverse()
    analyze(observations, tracker.targets, tracker.indices, setup: tracker.setup)
  end

  @doc "Stops following."
  def stop(%Tracker{} = tracker), do: Tycho.Follow.stop(tracker.id, tracker.agent)

  @doc """
  The examples as plain rows (for `Kino.DataTable.new/1`), largest error first:
  `index`, `target`, `prediction`, `residual`, `best error` and its epoch.
  """
  def rows(%{examples: examples}) do
    examples
    |> Enum.filter(&is_number(&1.error))
    |> Enum.sort_by(&(-&1.error))
    |> Enum.map(fn e ->
      %{
        "index" => e.index,
        "target" => e.target,
        "prediction" => e.prediction,
        "residual" => e.residual,
        "best error" => e.best_error,
        "best epoch" => e.best_epoch
      }
    end)
  end
end
