defmodule Tycho.Performance do
  # Seconds lost in a whole run that are not worth a warning.
  @little 5

  @moduledoc """
  Where the time of a training goes, from the `meta.timing` of the events of
  `Tycho.Axon` (see "Timing" there), and what is slowing it down.

      perf = Tycho.Performance.new(batch_size: 64)
      perf = Tycho.Performance.observe(perf, meta)    # for each event
      Tycho.Performance.summary(perf)

  The time is split into:

    * **compute**: the training steps themselves;
    * **data**: between one step and the next, getting the next batch from the data
      stream, and any other handler of the loop;
    * **Tycho**: this library's own step events;
    * **after each epoch**: copying the weights for the epoch event, the gradients and
      the validation, when they are asked for.

  `summary/1` looks at the last epoch (or, before the first one ends, at the steps so
  far) and names the largest of them, with what to try:

    * data above 30% of each step: the input pipeline is the bottleneck;
    * work after each epoch above 25% of the epoch: validation, gradients or the weights;
    * Tycho above 10%: its events are too frequent (`every:`);
    * otherwise the computation itself, which only a faster compiler or device, larger
      batches or a smaller model change.

  The first step is kept apart: it compiles the model (with EXLA, often seconds).

  It follows one run at a time: a `:start` event starts over. When several runs train at
  once (`Tycho.Fork`) and it gets the events of all of them, each figure is from the run
  that reported last, and `summary/1` names them in `runs`: feed it the events of one.

  Each finding says how much time that took so far. Under #{@little} seconds in all it is a
  note (`"info"`) and not a warning: in a small network, whose steps take a tenth of a
  millisecond, most of the time is always around them, and nobody is waiting for it.
  """

  defstruct intervals: [],
            epochs: [],
            first_step: nil,
            batch_size: nil,
            compiler: nil,
            max: 600,
            runs: []

  @doc "A new accumulator. `:batch_size` turns steps per second into samples per second."
  def new(opts \\ []) do
    Tycho.Args.options!(opts, [:batch_size], "Tycho.Performance.new/1")

    case opts[:batch_size] do
      nil ->
        :ok

      n when is_integer(n) and n > 0 ->
        :ok

      other ->
        raise ArgumentError,
              ":batch_size must be a whole number above 0 (the rows in a batch), got: #{inspect(other)}"
    end

    %__MODULE__{batch_size: opts[:batch_size]}
  end

  @doc "Takes in one event's meta (others than start, step and epoch are ignored)."
  def observe(%__MODULE__{} = perf, %{type: :start} = meta),
    do: seen(%{new() | batch_size: perf.batch_size, compiler: meta[:compiler]}, meta)

  def observe(%__MODULE__{} = perf, %{type: :step, timing: %{steps: n} = t} = meta) when n > 0 do
    perf = seen(perf, meta)

    interval = %{
      run: meta[:run],
      step: meta[:step],
      epoch: meta[:epoch],
      steps: n,
      compute: t.compute,
      data: t.data,
      overhead: t.overhead
    }

    %{
      perf
      | intervals: squeeze(perf.intervals ++ [interval], perf.max),
        first_step: t[:first_step] || perf.first_step
    }
  end

  def observe(%__MODULE__{} = perf, %{type: :epoch, timing: %{} = t} = meta) do
    perf = seen(perf, meta)
    after_epoch = (t[:params] || 0) + (t[:gradients] || 0) + (t[:validation] || 0)

    epoch = %{
      run: meta[:run],
      epoch: meta[:epoch],
      steps: t.steps,
      compute: t.compute,
      data: t.data,
      overhead: t.overhead,
      seconds: t[:seconds],
      params: t[:params],
      gradients: t[:gradients],
      validation: t[:validation],
      after: after_epoch,
      total: (t[:seconds] || t.compute + t.data + t.overhead) + after_epoch,
      memory: t[:memory]
    }

    %{perf | epochs: perf.epochs ++ [epoch], first_step: t[:first_step] || perf.first_step}
  end

  def observe(perf, _meta), do: perf

  defp seen(perf, meta) do
    case meta[:run] do
      nil -> perf
      run -> if run in perf.runs, do: perf, else: %{perf | runs: perf.runs ++ [run]}
    end
  end

  # Beyond `max` intervals, neighbours are merged two by two: the whole run stays, at a
  # coarser grain for its oldest part.
  defp squeeze(intervals, max) when length(intervals) <= max, do: intervals

  defp squeeze(intervals, _max) do
    intervals
    |> Enum.chunk_every(2)
    |> Enum.map(fn
      [a] ->
        a

      [a, b] ->
        %{
          run: b[:run],
          step: b.step,
          epoch: b.epoch,
          steps: a.steps + b.steps,
          compute: a.compute + b.compute,
          data: a.data + b.data,
          overhead: a.overhead + b.overhead
        }
    end)
  end

  @doc """
  The current picture: `rate` (steps per second), `samples` (per second, with
  `:batch_size`), `step` (seconds per step), `shares` of the time (`compute`, `data`,
  `overhead`, `params`, `gradients`, `validation`, adding up to 1), `seconds` of each in
  the window, the `window` looked at (`"epoch N"` or `"the last N steps"`), `first_step`,
  `findings`, the largest first, `run`, the run of the window (`nil` when its steps come
  from several), and `runs`, the runs seen since the last start (more than one when
  several train at once).
  """
  def summary(%__MODULE__{} = perf) do
    case window(perf) do
      nil ->
        %{rate: nil, findings: [], first_step: perf.first_step, run: nil, runs: perf.runs}

      {label, w} ->
        steps_time = w.compute + w.data + w.overhead
        after_epoch = (w[:params] || 0) + (w[:gradients] || 0) + (w[:validation] || 0)
        total = steps_time + after_epoch
        rate = if steps_time > 0, do: w.steps / steps_time

        seconds = %{
          compute: w.compute,
          data: w.data,
          overhead: w.overhead,
          params: w[:params] || 0,
          gradients: w[:gradients] || 0,
          validation: w[:validation] || 0
        }

        shares = Map.new(seconds, fn {k, v} -> {k, if(total > 0, do: v / total, else: 0.0)} end)

        %{
          window: label,
          steps: w.steps,
          rate: rate,
          samples: rate && perf.batch_size && rate * perf.batch_size,
          step: if(w.steps > 0, do: steps_time / w.steps),
          seconds: seconds,
          shares: shares,
          first_step: perf.first_step,
          findings: findings(w, seconds, steps_time, total, perf),
          run: w[:run],
          runs: perf.runs
        }
    end
  end

  # The last finished epoch; before one ends, the last 20 intervals.
  defp window(%{epochs: [_ | _] = epochs}) do
    e = List.last(epochs)
    if e.steps > 0, do: {"epoch #{(e.epoch || 0) + 1}", e}
  end

  defp window(%{intervals: []}), do: nil

  defp window(%{intervals: intervals}) do
    last = Enum.take(intervals, -20)

    run =
      case last |> Enum.map(& &1[:run]) |> Enum.uniq() do
        [run] -> run
        _ -> nil
      end

    sum =
      Enum.reduce(last, %{run: run, steps: 0, compute: 0.0, data: 0.0, overhead: 0.0}, fn i,
                                                                                          acc ->
        %{
          run: run,
          steps: acc.steps + i.steps,
          compute: acc.compute + i.compute,
          data: acc.data + i.data,
          overhead: acc.overhead + i.overhead
        }
      end)

    {"the last #{sum.steps} steps", sum}
  end

  defp findings(w, s, steps_time, total, perf) do
    data = share(s.data, steps_time)
    overhead = share(s.overhead, steps_time)
    after_epoch = share(s.params + s.gradients + s.validation, total)
    spent = spent(perf)

    found =
      [
        data > 0.3 &&
          {data,
           finding(
             "data",
             level(spent.data),
             "Waiting for data",
             "#{pct(data)} of each step is spent between steps (#{ms(s.data / w.steps)} against #{ms(s.compute / w.steps)} of computation): the next batch is slow to arrive. #{in_all(spent.data)}",
             "Build the batches before training (Nx.to_batched/2 on tensors already in memory), move decoding and augmentation out of the stream or into a defn, or use larger batches. A slow handler of your own on :iteration_completed shows up here too."
           )},
        after_epoch > 0.25 && {after_epoch, after_epoch_finding(s, after_epoch, spent.after)},
        overhead > 0.1 &&
          {overhead,
           finding(
             "overhead",
             level(spent.overhead),
             "Tycho's own events",
             "#{pct(overhead)} of each step goes to Tycho: its step events, the widgets listening to them and the flight recorder, if on. #{in_all(spent.overhead)}",
             "Emit less often: a larger every: in Tycho.Axon.attach/2 (and flight: false when no loss spike is to be caught)."
           )}
      ]
      |> Enum.filter(& &1)
      |> Enum.sort_by(fn {share, _} -> -share end)
      |> Enum.map(&elem(&1, 1))

    found =
      if found == [] do
        [
          finding(
            "compute",
            "info",
            "The computation is the limit",
            "#{pct(share(s.compute, total))} of the time is the training steps themselves (#{ms(s.compute / max(w.steps, 1))} a step): nothing around them is slowing the training down.",
            "To go faster: #{compiler_text(perf.compiler)}larger batches (more samples per step for about the same time on a parallel device), a smaller model, or a GPU."
          )
        ]
      else
        found
      end

    found ++ compile_finding(perf, w)
  end

  # What went to each of them since the start.
  defp spent(%{epochs: [_ | _] = epochs}) do
    sum = fn key -> epochs |> Enum.map(&(&1[key] || 0)) |> Enum.sum() end
    %{data: sum.(:data), overhead: sum.(:overhead), after: sum.(:after)}
  end

  defp spent(%{intervals: intervals}) do
    sum = fn key -> intervals |> Enum.map(& &1[key]) |> Enum.sum() end
    %{data: sum.(:data), overhead: sum.(:overhead), after: 0}
  end

  defp level(seconds), do: if(seconds < @little, do: "info", else: "warning")
  defp in_all(seconds), do: "In all, #{secs(seconds)} so far."

  # Already compiled, or not known.
  defp compiler_text(compiler) when compiler in [nil, "nil", "Nx.Defn.Evaluator"],
    do: "a compiler such as EXLA if the model runs on Nx's default backend, "

  defp compiler_text(_), do: ""

  defp after_epoch_finding(s, share, spent) do
    {name, seconds, hint} =
      [
        {"the validation", s.validation,
         "Use a smaller validation set (a few thousand rows say as much), or run it every few epochs."},
        {"the gradients", s.gradients,
         "Use a smaller gradients: sample in Tycho.Axon.attach/2: a few hundred rows are enough."},
        {"copying the weights", s.params,
         "params: false in Tycho.Axon.attach/2 if no widget needs the weights, or fewer widgets that keep them."}
      ]
      |> Enum.max_by(&elem(&1, 1))

    finding(
      "after_epoch",
      level(spent),
      "Work after each epoch",
      "#{pct(share)} of each epoch comes after its steps, mostly #{name} (#{secs(seconds)}). #{in_all(spent)}",
      hint
    )
  end

  defp compile_finding(%{first_step: first}, w) when is_number(first) and w.steps > 0 do
    step = (w.compute + w.data + w.overhead) / w.steps

    if first > 1.0 and first > 20 * step do
      [
        finding(
          "compile",
          "info",
          "The first step compiled the model",
          "It took #{secs(first)}, against #{ms(step)} for the others.",
          "Once per run (and again when an epoch's last batch is smaller: drop it with Nx.to_batched(x, n, leftover: :discard) to avoid that)."
        )
      ]
    else
      []
    end
  end

  defp compile_finding(_, _), do: []

  defp finding(id, level, title, detail, hint),
    do: %{id: id, level: level, title: title, detail: detail, hint: hint}

  defp share(_part, total) when total <= 0, do: 0.0
  defp share(part, total), do: part / total

  defp pct(x), do: "#{round(100 * x)}%"

  defp ms(s) when s >= 0.1, do: "#{Float.round(s * 1000.0, 0) |> trunc()} ms"
  defp ms(s), do: "#{Float.round(s * 1000.0, 2)} ms"

  defp secs(s) when s >= 10, do: "#{round(s)} s"
  defp secs(s) when s >= 1, do: "#{Float.round(s * 1.0, 1)} s"
  defp secs(s), do: ms(s)
end
