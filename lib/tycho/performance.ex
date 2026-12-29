defmodule Tycho.Performance do
  # Seconds lost in a whole run that are not worth a warning.
  @little 5
  @fewer "Keep the ones you look at, or give them fewer rows: Confusion, Slices, Calibration, Threshold, Examples, Regression and Embeddings run the model after each epoch. In a long training, record it (record:) and open them on the recording afterwards."

  @moduledoc """
  Where the time of a training goes, from the `meta.timing` of the events of
  `Tycho.Axon` (see "Timing" there), of `Tycho.Loop` ("Where the time goes" there) or of a
  training in Python (its guide), and what is slowing it down.

      perf = Tycho.Performance.new(batch_size: 64)
      perf = Tycho.Performance.observe(perf, meta)    # for each event
      Tycho.Performance.summary(perf)

  The time is split into:

    * **compute**: the training steps themselves;
    * **data**: between one step and the next, getting the next batch from the data
      stream, and any other handler of the loop;
    * **Tycho**: this library's own step events;
    * **wait for the widgets**: those that run the model themselves (the confusion matrix,
      the slices, the embeddings...) share the device with the training, and with a compiler
      such as EXLA it does one computation at a time. It is what the steps taken meanwhile took
      above the others, and those may have been slowed too, by the rest of the work of the
      widgets: the whole wait may be longer. When the training ends it waits for those that
      are behind, 10 seconds at most for each: that is after its last epoch, in none of these
      times, and from a second on it is a finding of its own;
    * **after each epoch**: copying the weights for the epoch event, the gradients and
      the validation, when they are asked for; in a `Tycho.Loop`, also what its function does
      after its last step.

  A `Tycho.Loop` that does not tell its data from its steps (`Tycho.Loop.data/2`; in Python,
  `run.data(loader)`) has both in **compute**, and one without steps (`Tycho.Loop.step/2`)
  its whole epochs: `summary/1` says so.

  `summary/1` looks at the last epoch (or, before the first one ends, at the steps so
  far) and names the largest of them, with what to try:

    * data above 30% of each step: the input pipeline is the bottleneck;
    * work after each epoch above 25% of the epoch: validation, gradients or the weights;
    * Tycho above 10%: its events are too frequent (`every:`);
    * the widgets above 15%: too many of them run the model, or on too many rows;
    * otherwise the computation itself, which only a faster compiler or device, larger
      batches or a smaller model change. When a widget was running the model for more than
      15% of that time, or it is not known (an older recording), it says so: part of it may
      be the wait.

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
            language: nil,
            max: 600,
            at_end: [],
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

  @doc """
  Takes in one event's meta: the starts, the steps, the epochs, and the finding of the wait at
  the end. The others are ignored.
  """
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
      data: t.data || 0,
      overhead: t.overhead,
      widgets: t[:widgets] || 0,
      # nil when it is not known: in an older recording, and from Python.
      busy: t[:busy],
      split: t.data != nil
    }

    %{
      perf
      | intervals: squeeze(perf.intervals ++ [interval], perf.max),
        first_step: t[:first_step] || perf.first_step
    }
  end

  def observe(%__MODULE__{} = perf, %{type: :epoch, timing: %{} = t} = meta) do
    perf = seen(perf, meta)
    after_epoch = after_steps(t)

    epoch = %{
      run: meta[:run],
      epoch: meta[:epoch],
      steps: t.steps,
      compute: t.compute,
      data: t.data || 0,
      overhead: t.overhead,
      widgets: t[:widgets] || 0,
      busy: t[:busy],
      split: t.data != nil,
      seconds: t[:seconds],
      rest: t[:rest],
      params: t[:params],
      gradients: t[:gradients],
      validation: t[:validation],
      after: after_epoch,
      total:
        (t[:seconds] || t.compute + (t.data || 0) + t.overhead + (t[:widgets] || 0)) + after_epoch,
      memory: t[:memory],
      memory_of: t[:memory_of]
    }

    %{perf | epochs: perf.epochs ++ [epoch], first_step: t[:first_step] || perf.first_step}
  end

  def observe(%__MODULE__{} = perf, %{type: :findings, source: source, findings: [_ | _] = found})
      when source in [:performance, "performance"],
      do: %{perf | at_end: Enum.filter(found, &match?(%{id: "widgets_at_end"}, &1))}

  def observe(perf, _meta), do: perf

  @doc false
  # The finding of the seconds a training waited for its widgets when it ended, if they matter.
  def at_end(seconds) when seconds < 1, do: nil

  def at_end(seconds) do
    finding(
      "widgets_at_end",
      level(seconds),
      "The training waited for the widgets when it ended",
      "#{secs(seconds)} after its last epoch, for those that had not handled it yet (10 s at most for each). It is not in the time of any epoch.",
      @fewer
    )
  end

  defp after_steps(t),
    do: Enum.sum(for k <- [:rest, :params, :gradients, :validation], do: t[k] || 0)

  defp seen(perf, meta) do
    perf = %{perf | language: meta[:language]}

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
          overhead: a.overhead + b.overhead,
          widgets: a.widgets + b.widgets,
          busy: a.busy && b.busy && a.busy + b.busy,
          split: a.split and b.split
        }
    end)
  end

  @doc """
  The current picture: `rate` (steps per second), `samples` (per second, with
  `:batch_size`), `step` (seconds per step), `shares` of the time (`compute`, `data`,
  `overhead`, `rest`, `params`, `gradients`, `validation`, adding up to 1; `rest` is what the
  function of a `Tycho.Loop` does after its last step), `seconds` of each in the window,
  `split` (`false` when the wait for data is not known, and is in `compute`), the `window` looked at (`"epoch N"` or `"the last N steps"`), `first_step`,
  `findings`, the largest first, `run`, the run of the window (`nil` when its steps come
  from several), and `runs`, the runs seen since the last start (more than one when
  several train at once).
  """
  def summary(%__MODULE__{} = perf) do
    case window(perf) do
      nil ->
        %{rate: nil, findings: [], first_step: perf.first_step, run: nil, runs: perf.runs}

      {label, w} ->
        steps_time = w.compute + w.data + w.overhead + w.widgets
        total = steps_time + after_steps(w)
        rate = if steps_time > 0 and w.steps > 0, do: w.steps / steps_time

        seconds = %{
          compute: w.compute,
          data: w.data,
          overhead: w.overhead,
          widgets: w.widgets,
          rest: w[:rest] || 0,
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
          split: w.split,
          first_step: perf.first_step,
          findings: findings(w, seconds, steps_time, total, perf) ++ perf.at_end,
          run: w[:run],
          runs: perf.runs
        }
    end
  end

  # The last finished epoch; before one ends, the last 20 intervals.
  defp window(%{epochs: [_ | _] = epochs}) do
    e = List.last(epochs)
    # (Without steps, a Tycho.Loop has the time of its function in compute.)
    if e.steps > 0 or e.compute > 0, do: {"epoch #{(e.epoch || 0) + 1}", e}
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
      for key <- [:steps, :compute, :data, :overhead, :widgets], into: %{} do
        {key, last |> Enum.map(& &1[key]) |> Enum.sum()}
      end
      |> Map.merge(%{
        run: run,
        split: Enum.all?(last, & &1.split),
        busy: if(Enum.all?(last, & &1.busy), do: last |> Enum.map(& &1.busy) |> Enum.sum())
      })

    {"the last #{sum.steps} steps", sum}
  end

  defp findings(w, s, steps_time, total, perf) do
    data = share(s.data, steps_time)
    overhead = share(s.overhead, steps_time)
    widgets = share(s.widgets, steps_time)
    after_epoch = share(after_steps(s), total)
    spent = spent(perf)
    python? = perf.language == "python"
    # Said to be the widgets', it is not in doubt.
    doubt = if not python? and widgets <= 0.15, do: in_doubt(w.busy, steps_time)

    found =
      [
        data > 0.3 &&
          {data,
           finding(
             "data",
             level(spent.data),
             "Waiting for data",
             "#{pct(data)} of each step is spent between steps (#{ms(s.data / w.steps)} against #{ms(s.compute / w.steps)} of computation): most often the next batch being made. #{doubt && doubt <> " "}#{in_all(spent.data)}",
             if(python?,
               do:
                 "Give the DataLoader workers (num_workers=, with persistent_workers=True), keep the data decoded in memory (or, when it is small, on the GPU already), move the augmentation to the GPU, or use larger batches.",
               else:
                 "Build the batches before training (Nx.to_batched/2 on tensors already in memory), move decoding and augmentation out of the stream or into a defn, or use larger batches. With Axon.Loop, a slow handler of your own on :iteration_completed shows up here too."
             )
           )},
        after_epoch > 0.25 &&
          {after_epoch, after_epoch_finding(s, after_epoch, spent.after, python?)},
        widgets > 0.15 &&
          {widgets,
           finding(
             "widgets",
             level(spent.widgets),
             "The training waits for the widgets",
             "#{pct(widgets)} of each step goes to it, or more: some widgets run the model too, and the device does one computation at a time. Without them a step takes #{ms((steps_time - s.widgets) / w.steps)} or less, and #{ms(steps_time / w.steps)} with them. #{until(spent.widgets, perf)}",
             @fewer
           )},
        overhead > 0.1 &&
          {overhead,
           finding(
             "overhead",
             level(spent.overhead),
             "Tycho's own events",
             "#{pct(overhead)} of each step goes to Tycho: its step events, the widgets listening to them and the flight recorder, if on. #{in_all(spent.overhead)}",
             if(python?,
               do:
                 "Emit less often: a larger every= in tycho.Run (and no flight= when no loss spike is to be caught).",
               else:
                 "Emit less often: a larger every: in Tycho.Axon.attach/2 or Tycho.Loop.new/3 (and flight: false when no loss spike is to be caught)."
             )
           )}
      ]
      |> Enum.filter(& &1)
      |> Enum.sort_by(fn {share, _} -> -share end)
      |> Enum.map(&elem(&1, 1))

    found =
      cond do
        found != [] ->
          found

        w.steps == 0 ->
          [
            finding(
              "compute",
              "info",
              "Only whole epochs are timed",
              "The function of this Tycho.Loop takes #{pct(share(s.compute, total))} of the time (#{secs(s.compute)} in this epoch), and does not say when a step ends.",
              "Call Tycho.Loop.step/2 after each step to see how long they take."
            )
          ]

        # Each of them is small, and together they are not.
        w.split and doubt == nil and share(s.compute, total) < 0.8 ->
          [around_finding(s, w, total, python?)]

        true ->
          [
            compute_finding(
              w.split,
              doubt,
              python?,
              "#{pct(share(s.compute, total))} of the time is the training steps",
              "(#{ms(s.compute / w.steps)} a step)",
              if(python?,
                do:
                  "To go faster: torch.compile, mixed precision (torch.autocast), larger batches (more samples per step for about the same time on a GPU), or a smaller model.",
                else:
                  "To go faster: #{compiler_text(perf.compiler)}larger batches (more samples per step for about the same time on a parallel device), a smaller model, or a GPU."
              )
            )
          ]
      end

    found ++ compile_finding(perf, w)
  end

  defp around_finding(s, w, total, python?) do
    parts =
      [
        {s.data, "waiting for the next batch"},
        {after_steps(s), "after the steps of the epoch"},
        {s.widgets, "waiting for the widgets"},
        {s.overhead, "Tycho's own events"}
      ]
      |> Enum.map(fn {v, name} -> {share(v, total), name} end)
      |> Enum.filter(&(elem(&1, 0) >= 0.01))
      |> Enum.sort(:desc)

    finding(
      "around",
      "info",
      "Part of the time is around the steps",
      "#{pct(share(s.compute, total))} of the time is the training steps themselves (#{ms(s.compute / w.steps)} a step). The rest: " <>
        Enum.map_join(parts, ", ", fn {share, name} -> "#{pct(share)} #{name}" end) <> ".",
      if(python?,
        do:
          "None of them is large alone. The batches: more workers (num_workers=) or data ready in memory. After the steps: fewer validation rows, or a validation every few epochs.",
        else:
          "None of them is large alone. The batches: ready before the training (Nx.to_batched/2 on tensors in memory). After the steps: fewer validation rows, or a validation every few epochs."
      )
    )
  end

  # Few steps or none may have run alone, to compare with: the wait for a widget is then in the
  # computation, or in the data.
  defp in_doubt(nil, _steps_time),
    do:
      "Nothing says here whether a widget was running the model meanwhile (older recordings do not), and part of this may be the wait for it."

  defp in_doubt(busy, steps_time) do
    share = share(busy, steps_time)

    if share > 0.15,
      do:
        "A widget was running the model for #{pct(min(share, 1))} of the time, and part of this may be the wait for it."
  end

  @closed "See how long a step takes with the widgets closed: the training can be recorded (record:) and they open on the recording. "

  defp compute_finding(true, nil, _python?, share, each, hint) do
    finding(
      "compute",
      "info",
      "The computation is the limit",
      "#{share} themselves #{each}.",
      hint
    )
  end

  defp compute_finding(true, doubt, _python?, share, each, hint) do
    finding(
      "compute",
      "info",
      "The steps take the time",
      "#{share} themselves #{each}. #{doubt}",
      @closed <> "If it takes as long, it is the computation. " <> hint
    )
  end

  defp compute_finding(false, doubt, python?, share, each, hint) do
    apart = if python?, do: "for batch in run.data(loader)", else: "Tycho.Loop.data/2"

    finding(
      "compute",
      "info",
      "The steps take the time",
      "#{share}, with the getting of their batches #{each}: #{apart} tells them apart.#{doubt && " " <> doubt}",
      if(doubt,
        do:
          @closed <>
            "If it takes as long, and the batches are ready before the training, it is the computation. ",
        else: "If the batches are ready before the training, it is the computation. "
      ) <> hint
    )
  end

  # What went to each of them since the start.
  defp spent(%{epochs: [_ | _] = epochs}) do
    sum = fn key -> epochs |> Enum.map(&(&1[key] || 0)) |> Enum.sum() end

    %{
      data: sum.(:data),
      overhead: sum.(:overhead),
      widgets: sum.(:widgets),
      after: sum.(:after)
    }
  end

  defp spent(%{intervals: intervals}) do
    sum = fn key -> intervals |> Enum.map(& &1[key]) |> Enum.sum() end
    %{data: sum.(:data), overhead: sum.(:overhead), widgets: sum.(:widgets), after: 0}
  end

  defp level(seconds), do: if(seconds < @little, do: "info", else: "warning")
  # Of the widgets, the training may wait once more after its last epoch.
  defp until(seconds, %{epochs: [_ | _] = epochs}),
    do: "In all, #{secs(seconds)} up to the end of epoch #{(List.last(epochs).epoch || 0) + 1}."

  defp until(seconds, _perf), do: in_all(seconds)

  defp in_all(seconds), do: "In all, #{secs(seconds)} so far."

  # Already compiled, or not known.
  defp compiler_text(compiler) when compiler in [nil, "nil", "Nx.Defn.Evaluator"],
    do: "a compiler such as EXLA if the model runs on Nx's default backend, "

  defp compiler_text(_), do: ""

  defp after_epoch_finding(s, share, spent, python?) do
    {name, seconds, hint} =
      [
        {"the validation", s.validation,
         "Run it every few epochs, or, with more than a few thousand rows, on fewer: they say as much."},
        {"the gradients", s.gradients,
         "Use a smaller sample in gradients: (Tycho.Axon.attach/2, Tycho.Loop.new/3): a few hundred rows are enough."},
        {if(python?,
           do: "what the training does after its last step",
           else: "what your function does after its last step"
         ), s.rest,
         "If it is a validation: run it every few epochs, or, with more than a few thousand rows, on fewer: they say as much. If it makes samples: fewer or shorter ones."},
        {if(python?, do: "measuring the layers", else: "copying the weights"), s.params,
         if(python?,
           do: "Leave model= out of run.start if nobody looks at the gradients.",
           else:
             "params: false in Tycho.Axon.attach/2 (no params: in Tycho.Loop.new/3) if no widget needs the weights, or fewer widgets that keep them."
         )}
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

  defp compile_finding(%{first_step: first} = perf, w) when is_number(first) and w.steps > 0 do
    step = (w.compute + w.data + w.overhead + w.widgets) / w.steps

    if first > 1.0 and first > 20 * step do
      python? = perf.language == "python"

      [
        finding(
          "compile",
          "info",
          if(python?,
            do: "The first step took much longer",
            else: "The first step took much longer"
          ),
          "It took #{secs(first)}, against #{ms(step)} for the others.",
          if(python?,
            do:
              "Once per run: the GPU starts, the loader its workers, and torch.compile, if used, compiles the model (again when the last batch is smaller: drop_last=True avoids that).",
            else:
              "Usually the compilation of the model, once per run (and again when an epoch's last batch is smaller: drop it with Nx.to_batched(x, n, leftover: :discard) to avoid that)."
          )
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
