# Is it fast enough?

A slow training may need all that computation, or spend most of its time waiting: for
the next batch, for a validation pass, for copies nobody looks at. From outside both
look the same.

```elixir
Tycho.Kino.Performance.new(batch_size: 64)

loop |> Tycho.Axon.attach(every: 10) |> Axon.Loop.run(data, init, epochs: 10)
```

![93% of each step spent waiting for the next batch](images/performance.png)

`Tycho.Axon.attach/2` times every step from Axon's own events (`timing: false` turns
it off); the widget shows:

* steps and samples per second, the time of a step, the first step (which compiles the
  model) and the memory of the BEAM;
* where the time goes, as one bar: the steps themselves (**compute**), the gaps between
  them (**data**: getting the next batch, and any other handler), Tycho's own events,
  the wait for [the widgets that run the model](#the-widgets-run-the-model-too), and the work after each epoch: **validation**, **gradients**, **copying the weights**;
* what is slowing the training down, and what to try;
* the time per step through the run (spikes, a pipeline slowing down), and a table per
  epoch.

| What dominates | What it means | What to try |
|---|---|---|
| compute | nothing around the steps is in the way | EXLA, larger batches, a smaller model, a GPU |
| data (above 30%) | most often the next batch is slow to arrive | build batches before training; decode and augment in a compiled `defn` |
| after each epoch (above 25%) | validation, gradients or weight copies | a smaller validation set or `gradients:` sample, `params: false` |
| Tycho (above 10%) | step events too frequent | a larger `every:` |
| the widgets (above 15%) | several of them run the model on the training's device | keep the ones you look at, or give them fewer rows |

The steps of a small network take a tenth of a millisecond, and most of the time is then
around them. That is worth a note, not a warning: each finding says how much time it took in
all, and it is a warning from 5 seconds on.

## The widgets run the model too

The confusion matrix, the slices, the calibration, the threshold, the examples and the
embeddings run the model on their rows after each epoch. EXLA does one computation at a time
on a device, and the next steps wait for theirs. In a small convolutional network over sounds
(920 validation rows, on a CPU), a step of 10.4 ms took 17.4 ms with six of them open. The wait
shows in the step, or, when the batches are cut from a tensor as they are asked for, between
steps, as if the data were slow. The widget tells it apart: it compares the steps taken while a
widget was running the model with the others.

Above those 15%, take it for the least they cost. In a short epoch few steps are left to compare
with, and those are slowed too by the rest of what the widgets do: on three small networks it said 17%
to 38% where the training alone, timed apart, showed 24% to 61%. Below a tenth it may be nothing but
steps that vary. When it finds little and a widget was at it for much of the time, the note says so in
place of blaming the computation.

They cost the same whatever the size of the training set: with few rows in it, epochs are short
and the share is large. In a long training, record it and
[open them on the recording](record_and_replay.md) afterwards.

## Loops of your own, and how it is measured

A loop of your own is timed too, if it is a `Tycho.Loop` that calls `Tycho.Loop.step/2` after
each step. The time of a step then has in it the getting of its batch, and the widget says so;
`Tycho.Loop.data/2` around the batches tells them apart. What the function does after its last
step (its validation, say) has a part of its own. See [Without Axon](without_axon.md).

`Tycho.Performance` is the same without Kino: feed it the events' `meta` and ask for
`summary/1`.

A step ends where Axon's step function returns, before any handler of the loop: those
(yours, and Axon's log) are between steps, with getting the next batch, wherever they
were added. Tycho's step events and its flight recorder are Tycho's part. On a CPU,
with EXLA or without, each of these is measured where it is spent: in our tests, 3.51 s
measured between steps for 3.52 s of a slow handler, 6.75 s for 6.75 s of a slow stream.

A wait also slows the step after it: with EXLA on a CPU, a step of 1.4 ms took 5 ms after
waiting 10 ms for its batch. Taking the wait away then saves more than its share of the
bar.

The widget follows one run: a new run starts it over. When several train at once
(`Tycho.Fork`), give it `run:`; without, each figure is from the run that reported last,
and it says so.

The first step is kept apart: it compiles the model. The first epoch's validation and gradients
also include compiling them. On a GPU a step can return before its computation ends,
so part of the compute may show up between steps (not measured: our tests ran on a
CPU, where EXLA returns once the step is done). The memory is the BEAM's: tensors on
a device are not in it.

Notebook: [`performance.livemd`](https://github.com/RicardoSantos-99/tycho/blob/main/notebooks/performance.livemd) (augmentation in the data stream, uncompiled and then
compiled; a validation set too large for short epochs; batch sizes).
