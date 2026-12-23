defmodule Tycho.Flight do
  @moduledoc """
  A flight recorder for loss spikes: which examples made the loss jump?

  > #### Experimental {: .warning}
  >
  > Its functions and options may still change in a 0.x version.

  The loss of a training goes up from one step to the next by a factor of five, then
  comes back down. The curve shows that it happened, not why. The recorder keeps, at
  every step, the batch about to be trained on and the state the step starts from
  (references, not copies); when the loss of a step is far above the steps before it,
  it keeps those two, and `explain/4` takes the step apart, example by example.

      loop
      |> Tycho.Axon.attach(run: "r", flight: true)
      |> Axon.Loop.run(Tycho.Flight.batches(train), Axon.ModelState.empty(), epochs: 10)

      Tycho.Kino.Flight.new(run: "r", model: model, loss: :mean_squared_error)

  `flight: true` in `Tycho.Axon.attach/2` measures the loss of each step (from
  Axon's running mean: a read of the loss at every step) and calls a step a **spike**
  when its loss is far above the last `window` (50) steps: `factor` (4) times their
  median, and above that median by `factor` times the usual change from one step to the
  next (the 80th percentile of those changes). The second part is what keeps a
  classifier quiet: late in training most of its batches cost little and one with a hard
  example costs several times the median, as usual; measured on MNIST and on a
  two-class toy, the median alone called one step in 8 to 20 a spike, where both call
  one in 60 to 300. A spike is looked for from the 21st step of a training on, 4 steps
  at least after the previous one, and while the median is above 0 (4 times a negative
  loss, such as a log-likelihood's, means nothing). A
  spike is a `:spike` event (its step, its loss, the median, the losses before it)
  and a finding of the diagnosis (`"loss_spike"`, source `flight`), so that
  `Tycho.Diagnosis.act(%{"loss_spike" => :break})` stops the training right after
  it. The first `keep`
  (5) spikes of a training also keep their batch and the weights before the step, as
  a checkpoint does: in the event, and in the recording.

  The loss of a step is the running mean Axon keeps, taken apart: `mean × i - before ×
  (i - 1)`, in 32-bit floats as Axon keeps it. It is off by about `1e-7 × step × mean`
  (measured: up to 2.6e-4 at step 22,500 of an MNIST training): a spike is far larger, but
  late in a long training a step's loss can read as slightly negative.

  The batch is only known when the data goes through `batches/1`, which tells the
  training process which batch it is about to train on.

  With `donate_state?: true` (an option of `Axon.Loop.run/4` from Axon 0.9 on) and a
  compiler that honors it, such as EXLA, each step writes over the weights it started
  from. Spikes are still found, but not taken apart: `explain/4` says why.

  A training you wrote yourself has the same recorder: `flight: true` in `Tycho.Loop.new/3`,
  with the batch of each step and the weights it started from given to `Tycho.Loop.step/3`.

  A training in Python (PyTorch) finds its spikes the same way and takes them apart
  itself (`flight=` in `run.start()`: see `guides/from_python.md`); its spikes carry
  the shares already, and `explain/2` reads them, without Axon. `spikes/1`,
  `collect/1` and `Tycho.Kino.Flight` take both.

  ## What explain/4 says

  The gradient of a step is the sum of the gradients of its examples. Each example's
  **share** is how much of that sum goes its way: its gradient projected on the
  step's gradient, divided by the step's gradient's length squared. The shares add up
  to 1; a negative share pulls against the step. A spike carried by a few examples
  (one mislabeled point, an outlier of the target) shows as one or two shares near 1;
  a spike spread over the batch (a learning rate too high, an unlucky batch) as many
  small ones. The shares are computed with the weights before the step, in inference
  mode (no dropout).
  """

  # Axon is optional: it is only called with one of its models.
  @compile {:no_warn_undefined, Axon}

  @doc """
  Passes the batches of `data` through, telling the training process which one it is
  about to train on, for the flight recorder of `Tycho.Axon.attach/2`
  (`flight: true`). Give it to `Axon.Loop.run/4` instead of `data`.
  """
  def batches(data) do
    Stream.transform(data, 0, fn batch, k ->
      Process.put({__MODULE__, :batch}, {k, batch})
      {[batch], k + 1}
    end)
  end

  @doc """
  Collects the spikes of the trainings that run from now on (option `:run`: only this
  one), for `spikes/1`. Returns the collector's pid. Collecting again with the same
  `:id` (default `Tycho.Flight`) and `:run` replaces the previous collector.
  """
  def collect(opts \\ []) do
    Tycho.Args.options!(opts, ~w(run id)a, "Tycho.Flight.collect/1")
    {:ok, pid} = Agent.start(fn -> [] end)
    id = Keyword.get(opts, :id, __MODULE__)

    Tycho.listen(
      id,
      fn m, meta ->
        if meta[:type] == :spike, do: Agent.update(pid, &(&1 ++ [spike(m, meta)]))
      end,
      Keyword.take(opts, [:run])
    )

    pid
  end

  @doc """
  The spikes collected by `collect/1` (a pid), or those of a recording (a path), in
  order: maps with `:run`, `:epoch`, `:step`, `:loss`, `:median`, `:ratio`,
  `:window` (the losses of the steps before) and `:flight` (`%{batch, index,
  model_state}` for Axon, `%{index, explained}` from Python, `%{index, error}` when the
  step could not be taken apart, or `nil` beyond the first `keep`).
  """
  def spikes(pid) when is_pid(pid), do: Agent.get(pid, & &1)

  def spikes(path) when is_binary(path) do
    for %{measurements: m, metadata: %{type: :spike} = meta} <- Tycho.Recorder.read(path),
        do: spike(m, meta)
  end

  @doc false
  def spike(m, meta) do
    meta
    |> Map.take([:run, :epoch, :step, :median, :ratio, :window, :flight])
    |> Map.put(:loss, m["loss"])
  end

  @doc """
  Takes apart a spike that the training took apart itself (a training in Python with
  `flight={"model": model, "loss": loss_fn}`: see `guides/from_python.md`): the same
  result as `explain/4`, from the shares it sent. Option `:limit`.
  """
  def explain(spike, opts \\ []) when is_list(opts) do
    Tycho.Args.options!(opts, [:limit], "Tycho.Flight.explain/2")
    limit!(opts[:limit])
    head = head(spike)

    case spike[:flight] do
      %{explained: %{examples: [_ | _] = examples} = x} ->
        # A gradient that overflows has no shares.
        number = &if(is_number(&1), do: &1, else: 0.0)
        ranked = Enum.sort_by(examples, &(-number.(&1.share)))
        ranked = for e <- ranked, do: %{e | share: number.(e.share)}

        head
        |> Map.merge(%{
          n: x.n,
          examples: ranked,
          carry: carry(ranked),
          median_loss: x.median_loss,
          layers: Enum.sort_by(x.layers, &(-number.(&1.norm)))
        })
        |> with_text()
        |> limited(opts[:limit])

      %{error: error} ->
        Map.merge(head, %{
          examples: nil,
          text: "The examples of this step could not be taken apart: #{error}."
        })

      %{} ->
        Map.merge(head, %{
          examples: nil,
          text:
            "The training did not take this step apart: in Python, give flight=" <>
              "{\"model\": model, \"loss\": loss_fn} to run.start() and batch=(x, y) to " <>
              "run.step()."
        })

      nil ->
        Map.merge(head, %{
          examples: nil,
          text:
            "Only the first spikes of a training keep their batch to be taken apart " <>
              "(keep, in the flight recorder's options: 5 by default)."
        })
    end
  end

  @doc false
  # Can explain/2 say all there is (taken apart where it trained, or tried to be; or
  # not kept), rather than explain/4 here with Axon?
  def explained?(%{flight: nil}), do: true
  def explained?(%{flight: %{index: _} = flight}), do: not Map.has_key?(flight, :model_state)
  def explained?(_spike), do: false

  defp head(spike) do
    spike
    |> Map.take([:step, :epoch, :loss, :median, :ratio])
    |> Map.put(:batch, get_in(spike, [:flight, :index]))
  end

  ## What a training calls at every step (Tycho.Axon and Tycho.Loop)

  @doc false
  # The option `flight:`, checked.
  def prepare!(off) when off in [nil, false], do: nil
  def prepare!(true), do: prepare!([])

  def prepare!(opts) when is_list(opts) do
    Tycho.Args.options!(opts, ~w(factor window keep)a, "flight:")

    flight = %{
      factor: opts[:factor] || 4.0,
      window: opts[:window] || 50,
      keep: opts[:keep] || 5
    }

    unless is_number(flight.factor) and flight.factor > 1,
      do:
        raise(
          ArgumentError,
          "flight: factor: must be a number above 1, got: #{inspect(flight.factor)}"
        )

    # The rule needs 20 steps before it: a shorter window never found a spike.
    for {k, least} <- [window: 20, keep: 0],
        v = flight[k],
        not (is_integer(v) and v >= least),
        do:
          raise(
            ArgumentError,
            "flight: #{k}: must be an integer of #{least} or more, got: #{inspect(v)}"
          )

    flight
  end

  def prepare!(other),
    do:
      raise(
        ArgumentError,
        "flight: expects true or [factor: x, window: n, keep: n], got: #{inspect(other)}"
      )

  @doc false
  def none_seen, do: %{losses: [], kept: 0, last: nil, steps: []}

  @doc false
  # A step was done, with this loss. `about`: what goes with its event, its run, epoch and
  # step; `kept` gives the batch and the weights before it, and is only called for a spike.
  def seen(seen, _flight, loss, _about, _kept) when not is_number(loss), do: seen

  def seen(seen, flight, loss, %{step: step} = about, kept) do
    median = quantile(seen.losses, 0.5)

    # Far above the steps before: `factor` times their median, and `factor` times
    # the usual change from one step to the next (its 80th percentile). The losses
    # of a classifier's batches are skewed (a batch with a hard example costs
    # several times the median one): the median alone called one step in twenty a
    # spike. Changes, not the spread of the losses, so that the fall of the loss
    # early on does not hide a spike.
    changes =
      seen.losses
      |> Enum.chunk_every(2, 1, :discard)
      |> Enum.map(fn [a, b] -> abs(a - b) end)

    spike? =
      length(seen.losses) >= 20 and median > 0 and loss > flight.factor * median and
        loss - median > flight.factor * quantile(changes, 0.8) and
        (seen.last == nil or step - seen.last > 3)

    seen = if spike?, do: spiked(seen, flight, loss, median, about, kept), else: seen
    %{seen | losses: Enum.take([loss | seen.losses], flight.window)}
  end

  defp spiked(seen, flight, loss, median, %{step: step} = about, kept) do
    kept? = seen.kept < flight.keep
    steps = seen.steps ++ [step]

    meta =
      Map.merge(about, %{
        type: :spike,
        median: median,
        ratio: loss / median,
        window: Enum.reverse(seen.losses),
        flight: if(kept?, do: kept.())
      })

    Tycho.emit(%{"loss" => loss}, meta)

    Tycho.Diagnosis.report(
      :flight,
      [
        %{
          id: "loss_spike",
          level: "warning",
          title:
            if(steps == [step],
              do: "Loss spike at step #{step}",
              else: "#{length(steps)} loss spikes, the last at step #{step}"
            ),
          detail:
            "The loss of step #{step} was #{Float.round(loss / median, 1)}× the median of " <>
              "the #{length(seen.losses)} steps before it" <>
              if(steps == [step],
                do: ".",
                else: "; spikes at steps #{Enum.join(Enum.take(steps, -8), ", ")}."
              ),
          hint: "Tycho.Kino.Flight shows which examples of its batch carry the step's gradient."
        }
      ],
      run: about.run,
      epoch: about.epoch,
      # on: %{"loss_spike" => :break} pauses right after the step, not a few later.
      wait: true
    )

    %{seen | kept: seen.kept + if(kept?, do: 1, else: 0), last: step, steps: steps}
  end

  # Between the two nearest values (as NumPy's default): the median at 0.5.
  defp quantile([], _p), do: 0.0

  defp quantile(xs, p) do
    sorted = Enum.sort(xs)
    at = p * (length(sorted) - 1)
    i = trunc(at)
    low = Enum.at(sorted, i)
    low + (at - i) * (Enum.at(sorted, min(i + 1, length(sorted) - 1)) - low)
  end

  defp limit!(limit) do
    unless limit == nil or (is_integer(limit) and limit > 0),
      do: raise(ArgumentError, "limit: must be a positive integer, got: #{inspect(limit)}")
  end

  @doc """
  Takes a spike apart: the loss and the share of the step's gradient of each example
  of its batch (see the moduledoc), with `model` (the Axon model trained, or
  `fn weights, x -> predicted end`) and `loss` (an `Axon.Losses` function's name, or
  `fn y, predicted -> loss end`).

  Options: `:classes` (names, for targets that are classes), `:limit` (examples
  returned, the largest shares first; default all).

  Returns `%{step, epoch, batch, loss, median, ratio, n, examples, carry, layers,
  text}`: `batch` is the batch's position in its epoch (from 0: with data that is not
  shuffled, example `row` of batch `b` is row `b * batch_size + row` of the data);
  `examples` are `%{row, loss, share, norm, target, prediction, input}` (`row` in the
  batch, `norm` the length of its own gradient, `input` its first 8 input values),
  `carry` is `%{k, share}`, the fewest
  examples whose shares add up to half the step or more, `layers` the length of the
  step's gradient in each layer. Without a recorded batch, `examples` is `nil` and the
  text says why.
  """
  def explain(spike, model, loss, opts \\ []) do
    Tycho.Args.options!(opts, ~w(classes limit)a, "Tycho.Flight.explain/4")

    limit!(opts[:limit])
    head = head(spike)

    case spike[:flight] do
      # Taken apart in Python already.
      %{} = f when not is_map_key(f, :model_state) ->
        explain(spike, Keyword.take(opts, [:limit]))

      %{batch: {x, y}, model_state: %{} = state} when not is_nil(x) ->
        head
        |> Map.merge(take_apart(state, x, y, model, loss, opts))
        |> with_text()
        |> limited(opts[:limit])

      %{batch: nil} ->
        Map.merge(head, %{
          examples: nil,
          text:
            "The batch of this step was not recorded: give the data to Axon.Loop.run/4 " <>
              "through Tycho.Flight.batches/1."
        })

      _ ->
        Map.merge(head, %{
          examples: nil,
          text:
            "Only the first spikes of a training keep their batch and weights " <>
              "(flight: [keep: n])."
        })
    end
  end

  defp take_apart(state, x, y, model, loss, opts) do
    state = state |> Tycho.Checkpoint.copy() |> readable(model)
    predict = predictor(model)
    per_example = per_example(loss)
    summed = fn y, p -> per_example.(y, p) |> Nx.sum() end

    # The batch goes in as arguments: captured, its tensors would clash with the traced
    # ones under a compiler such as EXLA.
    grad =
      Nx.Defn.jit(fn state, x, y ->
        Nx.Defn.grad(state.data, fn p -> summed.(y, predict.(%{state | data: p}, x)) end)
      end)

    predicted = predict.(state, x)
    classes = opts[:classes] && Enum.map(opts[:classes], &to_string/1)
    classes? = match?(%Nx.Tensor{shape: {_, k}} when k > 1, predicted)
    # Several labels or several numbers a row are not one answer.
    one? = not match?(%Nx.Tensor{}, y) or Tycho.Args.targets(y) != :columns
    losses = per_example.(y, predicted) |> Nx.to_flat_list()
    n = length(losses)
    total = leaves(grad.(state, x, y))
    # In units of its largest number: the square of a huge one (that of an outlier of
    # the inputs) is more than 32 bits hold.
    unit = largest!(total)
    total = scaled(total, unit)
    length2 = dot(total, total)

    examples =
      for i <- 0..(n - 1) do
        g = grad.(state, row(x, i), row(y, i)) |> leaves() |> scaled(unit)

        %{
          row: i,
          loss: Enum.at(losses, i),
          input: input(x, i),
          share: if(length2 > 0, do: dot(g, total) / length2, else: 0.0),
          norm: unit * :math.sqrt(dot(g, g)),
          target: if(one?, do: y |> answer(i, classes) |> as_class(classes?, classes)),
          prediction: if(one?, do: answer(predicted, i, classes))
        }
      end

    ranked = Enum.sort_by(examples, &(-&1.share))

    %{
      n: n,
      examples: ranked,
      carry: carry(ranked),
      median_loss: losses |> Enum.sort() |> Enum.at(div(n, 2)),
      layers:
        total
        |> Enum.group_by(fn {[layer | _], _} -> layer end, fn {_, t} -> t end)
        |> Enum.map(fn {layer, ts} ->
          %{name: layer, norm: unit * :math.sqrt(Enum.sum(Enum.map(ts, &sum_sq/1)))}
        end)
        |> Enum.sort_by(&(-&1.norm))
    }
  end

  # Weights that came from Tycho.Loop, for a model of Axon.
  defp readable(%{__struct__: _} = state, _model), do: state
  defp readable(state, model) when is_function(model), do: state
  defp readable(%{data: weights}, _model), do: Tycho.Predict.model_state(weights)

  defp predictor(model) when is_function(model, 2),
    do: fn %{data: weights}, x -> model.(weights, x) end

  defp predictor(model), do: model |> Axon.build() |> elem(1)

  # The loss of each example: an Axon.Losses function without reduction, or a function
  # of two tensors applied row by row.
  defp per_example(name) when is_atom(name) do
    fn y, p ->
      l = apply(Axon.Losses, name, [y, p, [reduction: :none]])
      if Nx.rank(l) > 1, do: Nx.mean(l, axes: Enum.to_list(1..(Nx.rank(l) - 1))), else: l
    end
  end

  defp per_example(fun) when is_function(fun, 2) do
    fn y, p ->
      n = Nx.axis_size(y, 0)
      Nx.stack(for i <- 0..(n - 1), do: fun.(y[i..i], p[i..i]) |> Nx.reshape({}))
    end
  end

  defp row(%Nx.Tensor{} = t, i), do: t[i..i]
  defp row(%{} = m, i) when not is_struct(m), do: Map.new(m, fn {k, v} -> {k, row(v, i)} end)

  defp row(t, i) when is_tuple(t),
    do: t |> Tuple.to_list() |> Enum.map(&row(&1, i)) |> List.to_tuple()

  # A class (with its name) when the tensor has a column per class, else a number.
  defp answer(%Nx.Tensor{} = t, i, classes) do
    case Nx.shape(t) do
      {_, k} when k > 1 ->
        c = t[i] |> Nx.argmax() |> Nx.to_number()
        if classes, do: to_string(Enum.at(classes, c, c)), else: c

      _ ->
        t[i] |> Nx.reshape({:auto}) |> Nx.to_flat_list() |> hd()
    end
  end

  defp answer(_, _, _), do: nil

  defp input(%Nx.Tensor{} = x, i) do
    row = Nx.flatten(x[i])
    row |> Nx.slice([0], [min(8, Nx.size(row))]) |> Nx.to_flat_list()
  end

  defp input(_, _), do: nil

  # A target given as the index of its class, when the model's answer is a class.
  defp as_class(v, true, classes) when is_number(v) and v == trunc(v),
    do: (classes && Enum.at(classes, trunc(v))) || trunc(v)

  defp as_class(v, _, _), do: v

  # The float tensors of a gradient, by path, in a fixed order.
  defp leaves(tree, path \\ [])

  defp leaves(%Nx.Tensor{} = t, path),
    do: if(Nx.Type.float?(Nx.type(t)), do: [{Enum.reverse(path), t}], else: [])

  defp leaves(%{} = m, path) when not is_struct(m) do
    m
    |> Enum.sort_by(fn {k, _} -> to_string(k) end)
    |> Enum.flat_map(fn {k, v} -> leaves(v, [to_string(k) | path]) end)
  end

  defp leaves(_, _), do: []

  defp largest!(leaves) do
    largest =
      for {_, t} <- leaves, Nx.size(t) > 0, reduce: 0.0 do
        m ->
          case t |> Nx.abs() |> Nx.reduce_max() |> Nx.to_number() do
            v when is_number(v) and is_number(m) -> max(v, m)
            _ -> :nan
          end
      end

    cond do
      largest == :nan ->
        raise ArgumentError,
              "the step's gradient is not all numbers (NaN or infinite): no example has a " <>
                "share of it. Look at the largest losses of its batch, and for NaN in its rows"

      largest > 0 ->
        largest

      true ->
        1.0
    end
  end

  defp scaled(leaves, unit), do: for({path, t} <- leaves, do: {path, Nx.divide(t, unit)})

  defp dot(a, b) do
    Enum.zip_with(a, b, fn {_, x}, {_, y} -> Nx.sum(Nx.multiply(x, y)) |> Nx.to_number() end)
    |> Enum.sum()
  end

  defp sum_sq(t), do: t |> Nx.multiply(t) |> Nx.sum() |> Nx.to_number()

  defp carry(ranked) do
    Enum.reduce_while(ranked, {0, 0.0}, fn e, {k, sum} ->
      if sum >= 0.5, do: {:halt, {k, sum}}, else: {:cont, {k + 1, sum + e.share}}
    end)
    |> then(fn {k, share} -> %{k: k, share: share} end)
  end

  defp with_text(r) do
    head =
      "At step #{r.step} (epoch #{r.epoch + 1}) the loss of the batch was " <>
        "#{Tycho.WhatIf.num(r.ratio)}× the median of the steps before. "

    %{k: k, share: share} = r.carry
    top = hd(r.examples)
    largest = Enum.max_by(r.examples, & &1.loss)

    body =
      cond do
        k <= 2 and k * 4 <= r.n ->
          "#{k} of its #{r.n} examples #{if k == 1, do: "carries", else: "carry"} " <>
            "#{pct(share)} of that step's gradient: " <>
            "#{who(top)} alone #{pct(top.share)}, with a loss of " <>
            "#{Tycho.WhatIf.num(top.loss)} where the median example of the batch has " <>
            "#{Tycho.WhatIf.num(r.median_loss)}."

        # More than a quarter of the batch to carry half: spread over it.
        k * 4 > r.n ->
          "No few examples explain it: it takes #{k} of the #{r.n} to carry half of the " <>
            "step's gradient, which points at the step as a whole (the learning rate, " <>
            "the batch's mix) rather than at its examples."

        true ->
          "It takes #{k} of its #{r.n} examples to carry half of that step's gradient " <>
            "(#{pct(share)}): #{who(top)}, the largest share, #{pct(top.share)}, with a loss " <>
            "of #{Tycho.WhatIf.num(top.loss)} where the median example of the batch has " <>
            "#{Tycho.WhatIf.num(r.median_loss)}."
      end

    # The loss of an example and its pull on the weights can differ: an outlier of the
    # inputs pulls hard with a small loss; a wrong target where the model is flat, little.
    tail =
      if largest.row != top.row and largest.loss > top.loss,
        do:
          " The example with the largest loss, #{who(largest)} " <>
            "(#{Tycho.WhatIf.num(largest.loss)}), carries #{pct(largest.share)} of the " <>
            "step's gradient.",
        else: ""

    Map.put(r, :text, head <> body <> tail)
  end

  defp who(%{index: index}) when index != nil, do: "example #{index}"
  defp who(e), do: "row #{e.row}"

  defp limited(r, nil), do: r
  defp limited(r, limit), do: %{r | examples: Enum.take(r.examples, limit)}

  defp pct(x), do: "#{round(x * 100)}%"
end
