defmodule Tycho.LRFinder do
  @moduledoc """
  The learning-rate range test (Leslie Smith; the "LR finder" of fastai): train for a
  few hundred steps while the learning rate grows exponentially from tiny to huge, and
  look at the loss. Too small, nothing happens; too big, it explodes; the good rates are
  where the loss falls fastest.

      Tycho.Kino.LRFinder.new()          # the chart, before running
      result = Tycho.LRFinder.run(model, data, loss: :binary_cross_entropy, optimizer: :adam)
      result.suggestion                  #=> 0.0123

  The model starts from fresh weights and nothing is kept: it only measures. Every step
  emits a `%{type: :lr_range}` event (`"lr"`, `"loss"` and the smoothed `"smooth"`) and
  the end a `%{type: :lr_range_done}` with the result, so the chart draws live.

  ## Options

    * `:loss`: as in `Axon.Loop.trainer/3` (required);
    * `:optimizer`: a `Polaris.Optimizers` name (default `:adam`) or a function that takes
      the learning-rate schedule and returns an optimizer, e.g.
      `&Polaris.Optimizers.sgd(learning_rate: &1, momentum: 0.9)`;
    * `:min` and `:max`: the range of learning rates (default `1.0e-6` and `10.0`);
    * `:steps`: how many steps (default 100); the data is cycled if it is shorter;
    * `:stop_factor`: stop when the smoothed loss passes this multiple of the best
      (default 4). Of a loss that goes below zero, such as a log-likelihood, multiples mean
      nothing: there it stops when the loss is above the best by 3 times (one less than this)
      all that it had fallen;
    * `:run`: run name added to the events.

  ## Result

  `%{points: [%{lr, loss, smooth}], suggestion: lr, clear: boolean, lowest_at_end: boolean,
  steepest: lr, min_loss: lr}`:

    * `suggestion`: the rate of the lowest loss divided by 10 (also under `min_loss`). The
      lowest loss is right before the explosion, and a training needs a margin;
    * `clear`: whether the loss fell by more than the noise from batch to batch. When it is
      `false` the test learned nothing, and the suggestion is chance: give it more `:steps`,
      or a larger `:max`; if the loss rose from the first rates, a smaller `:min`;
    * `lowest_at_end`: whether the lowest loss is among the last rates of the test (its
      last 5%, two points at least). Then the test did not reach the rates that are too
      big, or only in its last steps, and a training at the suggestion may diverge: it did
      in 10 of the 11 such tests over 24 trainings on public data (a loss that falls to
      nearly 0 on most batches, as with rare classes, hides it). Take a smaller rate;
    * `steepest`: where the loss falls fastest, a common rule too, by the slope of a fifth
      of the test. `nil` when the loss never fell.

  They are measured on a centered moving average of the raw loss, which, unlike the live
  curve, does not lag.
  """

  if Code.ensure_loaded?(Axon) do
    @beta 0.98

    def run(model, data, opts) do
      Tycho.Args.options!(
        opts,
        ~w(loss optimizer min max steps stop_factor run)a,
        "Tycho.LRFinder.run/3"
      )

      loss =
        opts[:loss] ||
          raise(ArgumentError, "Tycho.LRFinder.run/3 needs loss: (as in Axon.Loop.trainer/3)")

      min = Keyword.get(opts, :min, 1.0e-6)
      max = Keyword.get(opts, :max, 10.0)
      steps = Keyword.get(opts, :steps, 100)
      stop_factor = Keyword.get(opts, :stop_factor, 4)
      run = Keyword.get(opts, :run)

      unless is_number(min) and is_number(max) and min >= 1.0e-30 and max > min and max <= 1.0e30,
        do:
          raise(
            ArgumentError,
            "need numbers 0 < :min < :max, from 1.0e-30 to 1.0e30, got: min #{inspect(min)}, max #{inspect(max)}"
          )

      unless is_integer(steps) and steps >= 10,
        do:
          raise(ArgumentError, ":steps must be an integer of 10 or more, got: #{inspect(steps)}")

      unless is_number(stop_factor) and stop_factor > 1,
        do:
          raise(
            ArgumentError,
            ":stop_factor must be a number above 1 (a multiple of the lowest loss), got: #{inspect(stop_factor)}"
          )

      if Enum.empty?(data), do: raise(ArgumentError, "the data has no batches")

      ratio = max / min
      lr_at = fn count -> min * :math.pow(ratio, count / (steps - 1)) end
      schedule = fn count -> Nx.multiply(min, Nx.pow(ratio, Nx.divide(count, steps - 1))) end
      optimizer = optimizer(Keyword.get(opts, :optimizer, :adam), schedule)

      {:ok, acc} = Agent.start_link(fn -> %{points: [], avg: 0.0, best: nil} end)

      record = fn state ->
        # The trainer keeps a running average of the loss. Set back to nothing after every
        # step, it is the loss of the last batch: the same, to the last bit. (Taken out of
        # the average instead, a loss near 0 came out below 0, by the rounding of the rest.)
        %{i: i, loss: running} = step = state.step_state
        batch = Nx.to_number(running)

        state = %{
          state
          | step_state: %{step | i: Nx.multiply(i, 0), loss: Nx.multiply(running, 0)}
        }

        result =
          Agent.get_and_update(acc, fn a ->
            n = length(a.points)
            lr = lr_at.(n)

            if is_number(batch) do
              avg = @beta * a.avg + (1 - @beta) * batch
              smooth = avg / (1 - :math.pow(@beta, n + 1))
              best = if a.best == nil or smooth < a.best, do: smooth, else: a.best
              point = %{lr: lr, loss: batch, smooth: smooth}
              points = [point | a.points]
              first = List.last(points).smooth
              above = &(&1 + (stop_factor - 1) * unit(points, first, &1))
              stop = n + 1 >= steps or (n >= 10 and smooth > above.(best))

              # A spike would squash the rest of the chart.
              shown = min(batch, above.(first))

              {{point, shown, stop}, %{a | points: points, avg: avg, best: best}}
            else
              {{nil, nil, true}, a}
            end
          end)

        case result do
          {nil, _, _} ->
            if Agent.get(acc, &(&1.points == [])) do
              raise ArgumentError,
                    "the loss was #{inspect(batch)} from the first step, at a learning rate of " <>
                      "#{min}: nothing to measure. Look for NaN in the data, or a loss that cannot " <>
                      "be computed on it"
            end

            {:halt_loop, state}

          {point, shown, stop} ->
            measurements = %{
              "lr" => point.lr,
              "loss" => point.loss,
              "smooth" => point.smooth,
              "shown" => shown
            }

            Tycho.emit(measurements, %{
              type: :lr_range,
              step: length(Agent.get(acc, & &1.points)),
              run: run
            })

            if stop, do: {:halt_loop, state}, else: {:continue, state}
        end
      end

      Tycho.emit(%{}, %{type: :lr_range_start, run: run, min: min, max: max})

      model
      |> Axon.Loop.trainer(loss, optimizer, log: 0)
      |> Axon.Loop.handle_event(:iteration_completed, record)
      |> Axon.Loop.run(Stream.cycle(data), Axon.ModelState.empty(), epochs: 1, iterations: steps)

      points = acc |> Agent.get(& &1.points) |> Enum.reverse()
      Agent.stop(acc)

      result = suggest(points)
      Tycho.emit(%{}, %{type: :lr_range_done, run: run, result: result})
      result
    end

    # What a multiple of the loss is measured in: the loss itself, or, when it is close to
    # 0, what the first batches differ by, as 4 times almost nothing is reached by chance.
    # Once it has been below zero, how far it has moved.
    defp unit(points, first, value) do
      losses = Enum.map(points, & &1.loss)
      # The newest come first: these are the first batches.
      {low, high} = losses |> Enum.take(-10) |> Enum.min_max()

      if value > 0 and Enum.min(losses) >= 0,
        do: max(value, high - low),
        else: Enum.max([abs(first), abs(first - value), high - low])
    end

    defp optimizer(name, schedule) when is_atom(name) do
      Code.ensure_loaded(Polaris.Optimizers)

      unless function_exported?(Polaris.Optimizers, name, 1),
        do: raise(ArgumentError, "no optimizer #{inspect(name)} in Polaris.Optimizers")

      apply(Polaris.Optimizers, name, [[learning_rate: schedule]])
    end

    defp optimizer(fun, schedule) when is_function(fun, 1), do: fun.(schedule)

    defp optimizer(other, _schedule) do
      ready = if is_tuple(other), do: " A ready optimizer keeps its own learning rate.", else: ""

      raise ArgumentError,
            "optimizer: takes a name from Polaris.Optimizers (:adam) or a function that " <>
              "takes the learning-rate schedule, as &Polaris.Optimizers.sgd(learning_rate: &1, " <>
              "momentum: 0.9), got: #{inspect(other)}." <> ready
    end
  end

  @doc """
  The suggestions for a list of `%{lr, smooth}` points (see the moduledoc), `:loss` too
  when there is one. Works on points from anywhere, e.g. a range test you ran yourself, or
  the events of one read back (their keys are strings). They are taken in the order of
  their rates, and a point whose loss is not a number (where it diverged) is left out.
  """
  def suggest(points) do
    points = points |> Enum.flat_map(&point/1) |> Enum.sort_by(& &1.lr)
    # The live curve is an exponential moving average, which lags: on it the fall seems
    # to happen at higher rates than it really does. The suggestions use a centered
    # moving average of the raw loss instead, which has no lag.
    centered = centered(points)

    # Skip the first 10%: the first values are just a few noisy batches.
    skip = max(1, div(length(centered), 10))
    usable = if length(centered) > skip + 1, do: Enum.drop(centered, skip), else: centered
    min_point = if usable == [], do: nil, else: Enum.min_by(usable, & &1.smooth)

    # Only up to the minimum: after it the loss is already climbing.
    upto =
      case min_point do
        nil -> []
        m -> Enum.take_while(usable, &(&1 != m)) ++ [m]
      end

    min_loss = min_point && min_point.lr / 10

    # Points after the lowest: none or few, and the test did not see where the rates are too
    # big, or only in its last steps.
    beyond = length(usable) - length(upto)

    %{
      points: points,
      steepest: steepest(upto, max(5, div(length(points), 5))),
      min_loss: min_loss,
      suggestion: min_loss,
      clear: min_point != nil and clear?(points, min_point.lr),
      lowest_at_end: min_point != nil and beyond < max(2, div(length(points), 20))
    }
  end

  @doc false
  # The curve the suggestion is read from, `[{lr, loss}]`, by the points of a result.
  def curve(points) do
    curve = points |> Enum.flat_map(&point/1) |> Enum.sort_by(& &1.lr) |> centered()
    Enum.map(curve, &{&1.lr, &1.smooth})
  end

  # The slope between two neighbors is mostly noise, and the steepest of them the largest
  # noise: the line goes through `size` points.
  defp steepest(upto, size) do
    upto
    |> Enum.chunk_every(size, 1, :discard)
    |> Enum.map(&{slope(&1), :math.sqrt(hd(&1).lr * List.last(&1).lr)})
    |> Enum.filter(&(elem(&1, 0) < 0))
    |> Enum.min_by(&elem(&1, 0), fn -> {nil, nil} end)
    |> elem(1)
  end

  defp slope(points) do
    xs = Enum.map(points, &:math.log10(&1.lr))
    mx = mean(xs)
    my = points |> Enum.map(& &1.smooth) |> mean()
    xy = Enum.zip_with(xs, points, &((&1 - mx) * (&2.smooth - my))) |> Enum.sum()
    xy / (xs |> Enum.map(&((&1 - mx) ** 2)) |> Enum.sum())
  end

  # The lowest mean against that of the first quarter, whose rates are too small to do
  # anything, in standard errors. It is the lowest of many, hence more than the usual 2: of
  # 900 tests of 50 to 300 steps with a rate that does nothing, none got there.
  @clear 3.5
  @first 5

  defp clear?(points, at) do
    losses = Enum.map(points, &Map.get(&1, :loss, &1.smooth))
    first = Enum.take(losses, max(5, div(length(losses), 4)))
    half = half(length(losses))
    i = Enum.find_index(points, &(&1.lr == at))
    around = Enum.slice(losses, max(0, i - half)..(i + half))

    cond do
      length(around) < 2 ->
        false

      i - half >= length(first) and fell?(first, around, variance(first)) ->
        true

      # With inputs that were not scaled, the loss falls in the first quarter already, and that
      # fall is no noise: only the first few are from before it, and the noise is that from one
      # batch to the next. Then every loss of the lowest place has to be below a quarter of them all.
      i - half >= @first ->
        start = Enum.take(losses, @first)
        noise = losses |> Enum.take(i + half + 1) |> jumps()

        Enum.max(around) < Enum.min(start) - 0.75 * abs(Enum.min(start)) and
          fell?(start, around, noise)

      true ->
        false
    end
  end

  defp fell?(from, to, noise) do
    error = :math.sqrt(noise / length(from) + max(noise, variance(to)) / length(to))
    mean(from) - mean(to) > @clear * error
  end

  # The variance of what is around a curve, from its jumps: the median one, as those of a
  # steep fall are few.
  defp jumps(losses) do
    squares = losses |> Enum.zip_with(tl(losses), &((&1 - &2) ** 2)) |> Enum.sort()
    Enum.at(squares, div(length(squares), 2)) / 0.91
  end

  defp point(p) do
    get = fn key -> Map.get(p, key, Map.get(p, to_string(key))) end
    taken = for key <- [:lr, :loss, :smooth], v = get.(key), into: %{}, do: {key, v}

    taken = Map.put_new(taken, :smooth, taken[:loss])

    if Enum.all?(Map.values(taken), &is_number/1) and is_number(taken[:lr]) and
         is_number(taken[:smooth]),
       do: [taken],
       else: []
  end

  defp mean(list), do: Enum.sum(list) / length(list)

  defp variance(list) do
    m = mean(list)
    (list |> Enum.map(&((&1 - m) ** 2)) |> Enum.sum()) / (length(list) - 1)
  end

  defp half(n), do: max(1, div(n, 30))

  defp centered(points) do
    values = Enum.map(points, &Map.get(&1, :loss, &1.smooth)) |> List.to_tuple()
    n = tuple_size(values)
    half = half(n)

    points
    |> Enum.with_index()
    |> Enum.map(fn {p, i} ->
      window = for j <- max(0, i - half)..min(n - 1, i + half), do: elem(values, j)
      %{lr: p.lr, smooth: Enum.sum(window) / length(window)}
    end)
  end
end
