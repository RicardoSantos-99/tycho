# What works with what

What Tycho promises, and for which models. For a model in Axon that reads a table, images or
text, and answers in one of the ways below:

1. **A panel does not show a false number in silence.** What it cannot read, it refuses, or says
   that it is not for it.
2. **Watching a training does not change it or stop it**, and a recording is not lost.
3. **What is meant to stay does not change without notice**: see
   [Stability](https://github.com/RicardoSantos-99/tycho#stability).

If one of these fails you, it is a bug: please
[open an issue](https://github.com/RicardoSantos-99/tycho/issues). What is known not to be told,
or to be less exact, is in [Known limits](known_limits.md).

## Which panel takes which answer

* **yes**: it measures it, however it is written: probabilities or logits, a class as its index or
  one-hot, a column as `{n}` or `{n, 1}`.
* **one**: one column at a time. Without being told which, it takes the first and says so, or
  refuses and says how to give it one.
* **no**: it refuses, or says that this is not for it, on the panel or in the log.

The panels of classes and labels:

| The model answers | Confusion | Examples | Calibration | Threshold | Labels |
|---|---|---|---|---|---|
| one of several classes | yes | yes | yes | one | no |
| yes or no | yes | yes | yes | yes | yes |
| yes or no, in two outputs | yes | yes | yes | yes | no |
| a number | no | no | no | no | no |
| several numbers | no | no | no | no | no |
| several labels | one | one | one | one | yes |
| a copy of its input | no | no | no | no | no |
| a score with no limit | no | no | no | no | no |
| one for each position | no | no | no | no | no |

Those of numbers and of copies, and the two that take nearly all:

| The model answers | Regression | Forecast | Anomaly | Slices | Embeddings |
|---|---|---|---|---|---|
| one of several classes | no | no | no | yes | yes |
| yes or no | no | no | no | yes | yes |
| yes or no, in two outputs | no | no | no | yes | yes |
| a number | yes | yes | no | yes | yes |
| several numbers | one | yes | no | one | one |
| several labels | no | no | no | one | one |
| a copy of its input | one | no | yes | one | one |
| a score with no limit | no | no | no | no | yes |
| one for each position | no | no | no | no | no |

The tests of Tycho read these tables and hold every cell to them, a `yes` against numbers worked
out without Tycho.

* **One of several classes**: a `:softmax` at the end, or its logits.
* **Yes or no**: a `:sigmoid` at the end, or its logit.
* **Several labels**: each row may have many, or none; a column of 0 and 1 for each.
* **A copy of its input**: an autoencoder.
* **A score with no limit**: a distance or an error that says how likely a yes is, with no
  probability of its own. `Tycho.Threshold` and `Tycho.Calibration` need a probability; `Anomaly`
  measures the errors of an autoencoder.
* **One for each position**: masks, the words of a sentence. The panels say how to give them an
  answer per row, and [One answer per pixel](one_answer_per_pixel.md) has what does work.

The other panels do not depend on the answer: Curves, Progress, Compare, Health, Diagnosis,
Histograms, GradientFlow, Graph, Performance, Runs and the report follow any training, and Data
checks the table before it. Conv is for a model with convolutions.

## What is still experimental

It works, and it is tested, but it is outside the promise above: it may change in a 0.x version,
and less of it has been checked.

* **Masks**, and other answers with one value for each position.
* **Trainings in Python**, and the predictions that a training sends by itself
  (`Tycho.Predictions`).
* What if, forks, `Tycho.Loop`, the flight recorder, `Tycho.Samples`, remote trainings,
  hyperparameter search, seeds, two models compared, landscapes and sharpness, optimizer races,
  genetic algorithms, attention and attribution, t-SNE and UMAP, and linked selections. Each of
  them says so in its documentation.
