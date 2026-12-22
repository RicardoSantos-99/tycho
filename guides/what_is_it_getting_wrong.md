# What is it getting wrong?

The curves average over every example. To see *which* examples the network gets wrong,
and why, follow each one through the training.

## Hard and mislabeled examples

```elixir
Tycho.Kino.Examples.new(model, x, y, classes: ["arm 1", "arm 2", "arm 3"])
```

![The suspect labels of spirals with 10% of the labels flipped: all 14 were flipped](images/examples.png)

At the end of every epoch, for a sample of the training set (`samples:`, 1000 by
default), the widget records the probability the network gives to each example's label
and sorts the examples into categories:

  * **suspect labels**: the network keeps preferring another class, by far (an *area under
    the margin* below -2, Pleiss et al., 2020: the label less than 14% as likely as that
    class), confidently, and in most epochs gives the label less than 20%. When that happens
    to most examples of a class, either the model has not learned the class, usually a rare
    one, or most of its labels are wrong: a few percent of wrong labels among the other
    classes can outnumber a rare one. They go to the next categories, and the widget names
    the class;
  * **never learned**: never right, and not a suspect label: border cases, wrong labels the
    network is not sure of, or a network too small for them;
  * **forgotten**: right at some epoch, wrong at the end;
  * **unstable**: right at the end, but forgotten at least once on the way (a
    *forgetting event*, Toneva et al., 2019);
  * **easy**: right from the first epochs and never forgotten. Often most of the examples: do
    not drop them all. In 12 trainings on public data they were 21% to 93% of the rows, and
    training again without them cost 7 to 74 points of accuracy, where as many rows drawn at
    random cost 0 to 8;
  * **learned**: the ordinary case.

The data map places each example by the mean probability of its label (up) and how much
it varied (right), as in Swayamdipta et al. (2020): easy examples at the top left,
ambiguous ones to the right, hard ones at the bottom left, with the wrong labels the network
has not learned by heart. Click an
example for its curve and the class predicted at each epoch. When the inputs are images,
the list and the details show them. When they are the ids of words, `text: sentences` shows
the sentences instead, here and in the other widgets that show examples.

Without Kino, the same analysis:

```elixir
tracker = Tycho.Examples.track(model, x, y, run: "noisy")
# ... train with Tycho.Axon.attach(run: "noisy") ...
result = Tycho.Examples.result(tracker)
Tycho.Examples.indices(result, :mislabeled)   # rows of x, most suspicious first
```

Look at the suspects before you fix or drop any: a label that is right and unlikely is told from
a wrong one only where the classes are well apart (a customer who leaves can look like those who
stay). And most wrong labels are not among them: those the network is unsure of are in *never
learned*, *forgotten* and *unstable*, and those it learns by heart are right at the end, often
from the first epochs. `Tycho.Examples` has a table of how far to trust it, measured on public
data with labels changed on purpose.

## Which classes

The [confusion matrix](generalizing.md) says which classes are mixed up, and shows the
examples of each cell.

## Several labels a row

A film is a drama and a romance: `y` has a column of 0 and 1 for each label, and the network ends
in a sigmoid for each. One panel has them all:

```elixir
Tycho.Kino.Labels.new(model, x_val, y_val, labels: genres, text: titles)
```

![Labels](images/labels.png)

The table has how well each label is told, and a click on one opens it: what each threshold would
find, its average precision by epoch, and the rows where the model is most surely wrong. In words,
it says which labels are never answered or told no better than by chance.

A label that few rows have hardly ever gets to a probability of 0.5, even when the model puts the
right rows first: of these 18 genres, 5 were never answered. `Tycho.Labels` finds a threshold for
each, and measures without a notebook:

```elixir
best = Tycho.Labels.thresholds(Axon.predict(model, state, x_val), y_val)

Tycho.Labels.measure(Axon.predict(model, state, x_test), y_test, labels: genres, threshold: best)
```

During a training, `predictions:` sends what it answers, and then neither the panel nor the report
of its recording needs the model or the data:

```elixir
Tycho.Axon.attach(loop,
  run: "films",
  model: model,
  loss: :binary_cross_entropy,
  validation: {x_val, y_val},
  predictions: [classes: genres]
)

Tycho.Kino.Labels.new(run: "films")
```

Each epoch then has the `validation_f1`, of all the answers together, and the
`validation_average_precision`, the mean of the labels. [From Python](from_python.md#the-predictions-what-it-gets-wrong-and-where),
`run.predictions` does the same.

Chosen on half of the 337 films and measured on the other half, they took the F1 from 0.47 to 0.54.

The panels of classes take one label at a time, with its column of `y` and of the model:

```elixir
k = Enum.find_index(genres, &(&1 == "Drama"))
drama = Axon.nx(model, & &1[[.., k..k]])

Tycho.Kino.Confusion.new(drama, x_val, y_val[[.., k]], classes: ["not Drama", "Drama"])
```

The same goes for the calibration, the slices, the examples and the attribution. The training is
still of the whole model, and these follow it.

`Axon.Loop.metric(:accuracy)` is of one class per row. Of several labels it compares the most
probable one with the first of the row: on the genres of 337 films it said 51%, when that label was
one of the film's in 69%. Measure the share of the labels that are right, with that of always
saying no beside it, as most labels are 0 (there, 92% against 90%):

```elixir
right = fn y, p -> Nx.mean(Nx.equal(Nx.greater(p, 0.5), y)) end

model
|> Axon.Loop.trainer(:binary_cross_entropy, :adam)
|> Axon.Loop.metric(right, "accuracy")
|> Tycho.Axon.attach(
  model: model,
  loss: :binary_cross_entropy,
  validation: {x_val, y_val},
  metrics: [accuracy: right]
)
```

## Rows that are not like the others

A network trained to copy its input, on nothing but normal payments (an autoencoder), copies the
odd ones badly. The error of each row finds frauds, faults or odd pictures with no example of one:

```elixir
Tycho.Kino.Anomaly.new(model, x_val, features: names)
Tycho.Kino.Anomaly.new(model, x_val, features: names, anomalies: fraud_val)
```

![Anomalies](images/anomaly.png)

It has the error of each row and a threshold to drag, how much of the error is of each column, and
the rows copied worst, each with the values that do not fit. `x` can be a table, a series or images.

With a few known anomalies (the second line), it says how well they come first, next to an answer
that needs no model: how far each row is from the mean. On these 57 frauds among 42 721 payments the
two are level (AUC 0.95 both), and the panel says so: the frauds are values far from the usual.

Without any, `Tycho.Anomaly.shuffle/1` asks whether the model learned what ties the columns. It
gives each column the values of other rows, and a model that learned it copies those rows worse:

```elixir
copies = Axon.predict(model, state, x_val)
shuffled = Axon.predict(model, state, Tycho.Anomaly.shuffle(x_val))
Tycho.Anomaly.findings(copies, x_val, shuffled: shuffled)
```

The panel does this by itself on tables. To choose a threshold on the validation set and measure
it on the test set:

```elixir
best = Tycho.Anomaly.measure(copies, x_val, anomalies: fraud_val, recall: 0.8)

Axon.predict(model, state, x_test)
|> Tycho.Anomaly.measure(x_test, anomalies: fraud_test, threshold: best.threshold)
```

From an error of 3.69 on, it finds 46 of the 57 frauds with 527 false alarms, and in the test set
62 of the 70 with 571.

The panel does not need the model when the training sends the errors, which also puts it in the
report of a recording. In Python it is [`run.copies`](from_python.md); in Axon, with the validation
rows as their own targets:

```elixir
loop
|> Tycho.Axon.attach(
  run: "payments",
  model: model,
  loss: :mean_squared_error,
  validation: {x_val, x_val},
  predictions: [anomalies: fraud_val, features: names]
)

Tycho.Kino.Anomaly.new(run: "payments", recall: 0.8)
```

Each epoch then gets its `validation_auc` and its `validation_average_precision`. With anomalies
among the rows, the validation loss counts their errors too. The rows and the copies stay where they
are, but for those copied worst and the anomalies copied best, 12 of each at most: 0.4 MB an epoch
for these 42 721 payments.

## One example in every widget

Give the widgets the same tensor and they are linked (`Tycho.Selection`): an example
picked in one is picked in the others.

```elixir
Tycho.Kino.Confusion.new(model, x_test, y_test, classes: digits)
Tycho.Kino.Embeddings.new(model, x_test, y_test, classes: digits)
Tycho.Kino.Examples.new(model, x_test, y_test, classes: digits)
Tycho.Kino.Attribution.new(model, x_test, y: y_test, classes: digits)
```

Click an error in a confusion cell: Attribution explains it (adding it to its examples
when it was not one), Embeddings circles its point, Examples opens it in its category.
Clicking a point of the embeddings or a row of the hard examples works the same way.
Each widget samples its own rows; an example travels as its row in `x`, and a widget
that did not sample it says so. Widgets on different tensors are not linked; `link:
:name` links them anyway, `link: false` keeps one apart.

## What it produces

For a model that writes, answers or draws, look at its output, epoch after epoch:

```elixir
Tycho.Kino.Samples.new(fn state ->
  answers = Axon.predict(model, state, x_problems) |> decode()
  Enum.zip_with(problems, answers, fn p, a -> {p.question, a, p.answer} end)
end)
```

![The answers of a network that learned to add two-digit numbers](images/samples.png)

The function gets the weights as `Axon.predict/4` takes them and runs at the start and
after every epoch, in the background (an epoch that ends while it runs is skipped, and
the widget says how many were). It returns text, `{input, output}` or
`{input, output, expected}` tuples (each output marked right or wrong, compared by value,
tensors by their numbers, and the epoch scored), or a tensor of images. Images between 0
and 1 (or -1 and 1, or 0 and 255) are drawn on that one scale at every epoch, so their
greys compare; others are scaled per epoch, and the widget says so. One epoch at a time with a
slider, or all of them as a timeline: one row per epoch, so each answer can be followed
as it forms, and changes stand out.

Notebooks: [`samples.livemd`](https://github.com/RicardoSantos-99/tycho/blob/main/notebooks/samples.livemd) (a network learning two-digit addition, the units right
long before the tens, and an autoencoder's reconstructions sharpening),
[`hard_examples.livemd`](https://github.com/RicardoSantos-99/tycho/blob/main/notebooks/hard_examples.livemd) (spirals with 10% of the labels flipped: every
suspect is one of them, two in five of them are suspects, most of the rest never learned,
and training without the suspects improves the validation loss),
[`convolutions.livemd`](https://github.com/RicardoSantos-99/tycho/blob/main/notebooks/convolutions.livemd) (on MNIST it finds digits whose label is plainly wrong).
