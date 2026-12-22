# One answer per pixel

A segmentation says what each pixel of a picture is; a tagger, what each word of a sentence is.
The targets have an answer for each position of a row, as the index of its class (`{n, h, w}`)
or one-hot (`{n, h, w, classes}`), and so does what the model gives.

## The training

```elixir
accuracy = fn y, p ->
  Nx.mean(Nx.equal(Nx.argmax(y, axis: -1), Nx.argmax(p, axis: -1)))
end

state =
  model
  |> Axon.Loop.trainer(:categorical_cross_entropy, :adam)
  |> Axon.Loop.metric(accuracy, "accuracy")
  |> Tycho.Axon.attach(
    model: model,
    loss: :categorical_cross_entropy,
    validation: {x_test, y_test}
  )
  |> Axon.Loop.run(batches, Axon.ModelState.empty(), epochs: 10)
  |> Tycho.Axon.model_state()
```

The metric is a function because `Axon.Loop.metric(:accuracy)` takes a class per row, and raises
with one per pixel. Call it `"accuracy"`: the adapter then measures the validation accuracy over
the positions, and `Tycho.Health` can compare it with always giving the most common class.

A model of text that gives the next word at each place is trained the same way. With the targets
as indices, [leave the softmax out of the model](something_broken.md#a-loss-that-is-another-one-inside-the-training).
And `Axon.gru` and `Axon.lstm` start from random numbers that differ from row to row of a batch,
in the predictions too: the first answers of a sequence change with its place in the batch.
`recurrent_initializer: :zeros` makes them start alike.

That comparison matters here more than elsewhere. Where 9 pixels in 10 are background, a network
that answers background everywhere is right 90% of the time. The panel says so from the third
epoch on.

These need nothing else: Curves, Progress, Health, Gradient flow, Histograms, Performance, the
learning rate finder, the loss landscape, and the feature maps of a convolution.

### When the network has connections that skip layers

Put the connection that skips **first**:

```elixir
Axon.concatenate([skip, up])   # and not [up, skip]
Axon.add(skip, branch)         # and not (branch, skip)
```

In the other order, Axon (0.8.1 and 0.9.0) loses the averages that the batch norms of the
branch keep for use outside training. No error is raised, the training loss falls, and the
validation loss, measured with averages of 0 and 1, goes up as if the network overfitted.
Health tells the two apart: *never update their averages*.

## The masks, epoch by epoch

```elixir
Tycho.Kino.Samples.new(fn state ->
  model |> Axon.predict(state, x_test[0..7]) |> Nx.argmax(axis: -1)
end)
```

## How well each class is found

The accuracy of all the pixels together hides the small classes. The overlap of each one (the
IoU: what was right over all that is of the class or was said to be) does not:

```elixir
model |> Axon.predict(state, x_test) |> Tycho.Predictions.measure(y_test)
#=> %{accuracy: 0.979, iou: 0.581, classes: [%{class: 0, iou: 0.99, ...}, ...], ...}
```

During the training, `predictions:` measures it at each epoch, as `validation_iou`, and sends
some of the pixels, a few thousand spread over the pictures, with enough of the rarest class:

```elixir
Tycho.Axon.attach(loop,
  model: model,
  loss: :categorical_cross_entropy,
  validation: {x_test, y_test},
  predictions: [classes: ["background", "disc", "square"]],
  run: "masks",
  record: "runs"
)
```

They are what `Tycho.Kino.Confusion.new(run: "masks")`, `Calibration.new/1`, `Slices.new/1` and
`Examples.new/1` show, with no model and no data, and the report of the recording has them. Of a
small network, right about 98% of the pixels, the report said *Never its answer: square*: they
were 2% of the pixels, and nine in ten of them were taken for discs. Of 100 masks of 64 x 64 that took
18 ms an epoch.

## A training in Python

`run.predictions` takes the masks and the logits as they are, and measures the accuracy and the
overlap of all the pixels:

```python
run.predictions(masks, logits=logits, classes=["background", "disc", "square"])
run.epoch(validation_loss=val_loss)
```

The same widgets and the report show them. See [Trainings in Python](from_python.md).

## What takes one answer per row

With a model and its data, Confusion, Examples, Calibration, Threshold, Slices, Regression,
Attribution, Embeddings and `Tycho.Versus.models/4` measure one answer per row, and refuse
targets with more. Besides what the training sends, there are three ways to give them one.

**The pixels as rows**, for the functions that take probabilities. Some pictures are enough:

```elixir
classes = Nx.axis_size(y_test, -1)
probs = model |> Axon.predict(state, x_test[0..99]) |> Nx.reshape({:auto, classes})
labels = y_test[0..99] |> Nx.argmax(axis: -1) |> Nx.reshape({:auto})

calibration = Tycho.Calibration.measure(probs, labels)
curve = Tycho.Threshold.curve(probs, labels, class: 1)
```

The pixels of a picture go together, so they say less than as many separate rows: `chance` in
the calibration, which takes them for separate, is too small.

**One error per picture**, to find the pictures it does worst on, and what they have in common:

```elixir
answers = model |> Axon.predict(state, x_test) |> Nx.argmax(axis: -1)
masks = Nx.argmax(y_test, axis: -1)
errors = answers |> Nx.not_equal(masks) |> Nx.mean(axes: [1, 2])
worst = errors |> Nx.argsort(direction: :desc) |> Nx.slice([0], [8])

light = x_test |> Nx.mean(axes: [1, 2, 3]) |> Nx.greater(0.5) |> Nx.to_flat_list()
light = Enum.map(light, &if(&1 == 1, do: "light", else: "dark"))

slices =
  Tycho.Slices.from_errors(errors, x_test, by: [{"picture", light}], metric: "wrong pixels")
```

**A single pixel**, to see what it was decided from:

```elixir
pixel = Axon.nx(model, & &1[[.., 16, 16]])
Tycho.Kino.Attribution.new(pixel, x_test, y: y_test[[.., 16, 16]])
```

For Embeddings, give a label per picture, such as the class most of its pixels are of.
