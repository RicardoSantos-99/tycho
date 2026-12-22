# Is it generalizing?

A network can learn its training set by heart. The only way to know is to measure it on
examples it does not train on.

## Validation

```elixir
Tycho.Kino.Curves.new()
```

```elixir
model
|> Axon.Loop.trainer(:binary_cross_entropy, :adam, log: 0)
|> Axon.Loop.metric(:accuracy)
|> Tycho.Axon.attach(model: model, loss: :binary_cross_entropy, validation: {x_val, y_val})
|> Axon.Loop.run(data, Axon.ModelState.empty(), epochs: 200)
```

![Training loss falling while the validation loss climbs since epoch 21](images/validation.png)

At the end of every epoch the model is evaluated on `{x_val, y_val}` in inference mode
(no dropout), and the epoch event gets `"validation_loss"` and one
`"validation_<metric>"` per training metric. The curves draw both, with a dashed rule on
the epoch of the best validation value and how many epochs it has not improved: when
the training curve keeps falling and that number keeps growing, the network is
memorizing.

## The loss climbs, and the accuracy too

The validation loss and the validation accuracy can disagree. The loss also counts how sure
each answer was, so a few mistakes made with more and more confidence raise it while the model
gets more answers right. On questions of 50 types (TREC), a small transformer had its best
loss after 3 epochs. Stopped there, it was wrong 26.4% of the time, and left to train for 12,
20.3% (5 trainings of each; the difference is beyond what another seed would change).

So look at both. With an accuracy among the metrics, the overfitting alert of
`Tycho.Kino.Health` says what it was at the epoch of the best loss and what it is now, and
whether stopping would give answers up:

* if what matters is the answer, keep the epoch of the best accuracy;
* if it is the probability, keep the one of the best loss, or keep the answers and fix the
  confidence after: [temperature scaling](can_its_confidence_be_trusted.md#temperature-scaling)
  changes no answer.

## Which way is better

For the usual names Tycho knows whether lower or higher is better: lower for a loss, an
error, a cost, a regret or a distance, higher for an accuracy or a reward
(`Tycho.better?/4`). For a metric of yours, say it once, where the training is:

```elixir
|> Tycho.Axon.attach(
  model: model,
  loss: :mean_squared_error,
  validation: {x_val, y_val},
  metrics: [{"moves", &moves_to_solve/2}],
  modes: [moves: :min]
)
```

It holds for `validation_moves` too, and goes with the events and the recordings: the
curves, `Tycho.Kino.Compare`, the best checkpoint (`checkpoint: [best: "validation_moves"]`),
the runs table and the reports all pick the same epoch. Without it, a metric whose name
says nothing is taken as better when higher, and what shows its best value says
**highest**: a wrong guess is there to be seen. A run recorded without it is fixed with
`Tycho.Runs.annotate(run, modes: [moves: :min])`.

## Early stopping

The validation metrics also go into the loop state, as `Axon.Loop.validate/4` does, so
Axon's own handlers attached **after** the adapter can use them:

```elixir
|> Tycho.Axon.attach(model: model, loss: :binary_cross_entropy, validation: {x_val, y_val})
|> Axon.Loop.early_stop("validation_loss", patience: 15)
|> Tycho.Axon.run(data, Axon.ModelState.empty(), epochs: 500)
```

(`Tycho.Axon.run/4` is `Axon.Loop.run/4` plus the `:done` event Axon 0.9 does not
give when a handler halts the loop.)

## The confusion matrix

```elixir
Tycho.Kino.Confusion.new(model, x_val, y_val, classes: ["cat", "dog", "bird"])
```

![The confusion matrix of a small CNN on CIFAR-10, with the cats it took for dogs](images/confusion.png)

Every epoch, over `x_val`: rows are the true class, columns what the network said,
with precision, recall and F1 per class. Click a cell to see its examples, the most
confident errors first; when the inputs are images, as a gallery of pictures. With more than
12 classes the cells are small, and the pairs most often confused are listed beside them. Give it
the validation set: on the training set it only tells how well the network memorized.

A `-` is a number that does not exist: the precision of a class the network never answers, the
recall of one that no row has. Of a large set it takes 2000 rows, evenly spaced, and says so:
`samples: :all` takes them all. With few rows of a class its recall is rough: of 10 rows, one
more error is 10 points.

Notebook: [`overfitting.livemd`](https://github.com/RicardoSantos-99/tycho/blob/main/notebooks/overfitting.livemd) (a network memorizing noisy data, dropout and a smaller
network compared, early stopping).
