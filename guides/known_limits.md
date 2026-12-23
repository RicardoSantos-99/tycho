# Known limits

What Tycho does not tell you, or tells less well, as far as it is known. What each panel takes
is in [What works with what](what_works.md).

## A finding that may be wrong

* **Probabilities that are exactly 1.** A `:sigmoid` in 32 bits gives 1 for every logit above 17 or
  so. A model that sure of many rows ties them, and the AUC of Threshold and Labels, which is that of
  the ties, is lower than that of its logits. Without the sigmoid in the model, Tycho takes the
  logits and keeps the order.
* **Series that change slowly.** When the error of a row is nearly that of the row before (a
  correlation of 0.9 or more), Regression finds a pattern that is not there in about 1 of 5.
  `Tycho.Forecast` counts such rows in blocks and is wrong less often, but still in 10 to 17 of 100
  when that correlation is 0.95 to 0.98 and there are 300 rows. A season weaker than the noise may
  not be found.
* **Rows that go together** (photos of one patient, positions of one game) count as separate rows
  unless `group:` says otherwise. Slices and Versus take it, and warn when neighbors are alike;
  Calibration, Regression, Threshold and Labels do not.
* **The learning rate finder with a rare class.** Its suggestion can be too high when one class is in
  a few rows of a thousand: check it with a short training.

## What is not noticed

* **A sequence model that sees its answer**: attention without a mask, a convolution that looks
  ahead. Its loss is too good, and nothing says why. (In a forecast, inputs that have the answer are
  told.)
* **One network of a GAN that wins over the other.** Drawings that are all alike are told.
* **Several numbers to predict, in the check of the data.** `Tycho.Data.check/3` takes one target,
  and says so: give it a column at a time.

## What a panel does not do

* **Regression and Slices look at one output at a time**, the first unless `output:` says another.
* **Forecast needs the model in Elixir.** It does not take the predictions that a training sends, and
  is not in the report or in the table of runs.
* **Slices and Examples say in the log**, and not on the panel, that what the model gives looks like
  scores and not probabilities.
* **`run.predictions(values=)`, in Python, takes one number a row**, and refuses more.
* **The Lightning and Hugging Face callbacks** do not send the copies of an autoencoder: call
  `callback.run.copies`.

## What has not been measured

* An NVIDIA GPU, and several processes over NCCL. Several processes were run on a CPU, with gloo.
* What if, asked of a distributed training written by hand. The callbacks of Lightning and Hugging
  Face refuse it there.

## In what Tycho runs on

* **Axon up to 0.9** forgets `sparse: true` when the model ends in a softmax, and a recurrent layer
  can learn from its last step alone before Nx 1.0. Health tells both, and
  [Something broken](something_broken.md) has the ways out.
* **Axon 0.8.1 and 0.9.0** lose the averages of a batch norm in a branch when the connection that
  skips it is given second. Health tells, and [One answer per pixel](one_answer_per_pixel.md) has the
  order that works.
* **`Axon.gru` and `Axon.lstm`** start from random numbers that differ from row to row, in the
  predictions too. `recurrent_initializer: :zeros` makes them start alike.
