defmodule Tycho.Kino do
  @moduledoc """
  The Livebook widgets, by the question they answer. Each one is `Tycho.Kino.<Name>.new`,
  returns the widget and registers its listener: put it as the last expression of a cell,
  **before** the cell that trains (it only sees the runs that start after it).

      Tycho.Kino.Curves.new()

  Most take `:run` (only the training attached with the same `run:`) and `:id` (the
  listener's id: re-evaluating the cell replaces the widget instead of adding one).
  Those that draw a dataset take the same names: `:classes` (the names of the classes),
  `:features` (the names of the inputs), `:samples` (how many rows to use) and `:image`
  (how to draw a row as an image).

  Those that predict (the confusion matrix, examples, slices, calibration, regression,
  attribution, landscape, sharpness, and the examples of a what if) take an Axon model, or a
  function when the model is not the whole prediction, such as a game that does not allow
  every move: `fn params, x -> output end`, or `fn params, x, rows -> output end` with the
  index of each row in the data given (see the Getting started guide).

  **Is it learning?** `Tycho.Kino.Curves` (the metrics, training against validation),
  `Tycho.Kino.Progress` (where it is, pause and stop), `Tycho.Kino.Health` (NaN,
  divergence, spikes, dead neurons as they appear), `Tycho.Kino.Diagnosis` (everything
  found, most serious first), `Tycho.Kino.Performance` (where the time goes).

  **How is it learning?** `Tycho.Kino.Histograms` (weights, gradients and activations by
  layer), `Tycho.Kino.GradientFlow` (vanishing or exploding gradients),
  `Tycho.Kino.Graph` (the network itself), `Tycho.Kino.Embeddings` (what each layer does
  with the data), `Tycho.Kino.Conv` (filters and feature maps).

  **What is it getting wrong, and for whom?** `Tycho.Kino.Decision` (the decision map in
  2D), `Tycho.Kino.Boundary` (a perceptron's line), `Tycho.Kino.Confusion`,
  `Tycho.Kino.Examples` (the hard and forgotten examples), `Tycho.Kino.Slices` (groups
  where errors concentrate), `Tycho.Kino.Calibration` (whether its confidence can be
  trusted), `Tycho.Kino.Threshold` (from which probability on to answer yes),
  `Tycho.Kino.Regression` (a numeric target), `Tycho.Kino.Forecast` (what comes next in a
  series), `Tycho.Kino.Labels` (several labels a row), `Tycho.Kino.Anomaly` (rows that are not
  like the others), `Tycho.Kino.Samples` (what it produces).

  **Before training and between runs.** `Tycho.Kino.Data` (the data, checked),
  `Tycho.Kino.LRFinder` (the learning-rate range test), `Tycho.Kino.Compare` (runs
  overlaid), `Tycho.Kino.Runs` (a folder of recordings).

  **Experimental** (their options may still change in a 0.x version):
  `Tycho.Kino.WhatIf` (would a change have helped), `Tycho.Kino.Fork` (branches of a
  training), `Tycho.Kino.Flight` (the examples behind a loss spike),
  `Tycho.Kino.Seeds` (is the difference real), `Tycho.Kino.Versus` (two models on the same
  examples), `Tycho.Kino.Search` (a hyperparameter search), `Tycho.Kino.Attention`,
  `Tycho.Kino.Attribution` (which inputs pushed a prediction), `Tycho.Kino.Landscape` and `Tycho.Kino.Sharpness` (the loss around the
  weights), `Tycho.Kino.Race` (optimizers on a 2D function), `Tycho.Kino.Generations`
  (genetic algorithms).

  A widget that works on the weights of each epoch (the histograms, gradient flow,
  embeddings, convolution filters, confusion matrix, calibration, threshold, regression and slices)
  may take longer than an epoch of a small model. It does not fall behind: it skips the
  epochs it had no time for, and always ends on the last one. Only `Tycho.Kino.Examples`
  takes every epoch, since what it counts (an example forgotten, then learned again)
  needs them all.
  """
end
