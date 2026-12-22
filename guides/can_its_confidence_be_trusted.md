# Can its confidence be trusted?

A classifier gives a probability with each answer. Accuracy says how often the answer
is right; calibration says whether the probability means what it says: among the
predictions made with 90% confidence, are 90% right? It matters as soon as something
is decided from the probability: a threshold, a ranking, sending the uncertain cases to
a person, combining models.

Deep networks trained long are usually *overconfident*: they say 99% and are right 90%
of the time. It does not show in the accuracy, and it grows while the accuracy holds.

## During training

```elixir
Tycho.Kino.Calibration.new(model, x_val, y_val, classes: ["cat", "dog", "bird"])
```

![An overconfident network: the reliability diagram and what a temperature would fix](images/calibration.png)

Rendered before the training, it predicts `x_val` at the end of every epoch (from the
weights in the epoch events of `Tycho.Axon.attach/2`), with a slider and ▶:

* **the reliability diagram**: the predictions grouped by their confidence; each bar is
  the share right in its group, the dashed diagonal where it would equal the
  confidence. Red between a bar and the diagonal: overconfident there; blue:
  underconfident. Faint bars hold few predictions: their height is noise;
* **the confidence of the predictions**, right and wrong: a calibrated model can still
  be of little use if every prediction sits near the same confidence;
* **confidence and accuracy by epoch**: the space between the two lines is the gap;
* **ECE and NLL by epoch**, solid, and dashed what they would be after temperature
  scaling (below);
* the metrics at the epoch, and the findings of the last one in words.

The selector next to the slider switches from the predicted class's confidence to the
probability of one class. For a binary classifier, class 1 gives the usual diagram: of
the examples given a probability of 0.3 of being positive, are 30% positive?
(`class: 1` opens the widget on it.)

The same without a widget, for a script or a test:

```elixir
tracker = Tycho.Calibration.track(model, x_val, y_val)
# ... train ...
Tycho.Calibration.result(tracker).findings
```

Or after it, for a model you already have:

```elixir
state = Tycho.Axon.model_state(trained)   # trained: what Axon.Loop.run/4 returned
probs = Axon.predict(model, state, x_test)
Tycho.Calibration.observe(probs, y_test).findings
```

The probabilities are one column per class, or the single one of a sigmoid. Logits are fine too:
they are told apart by not being between 0 and 1.

## What the numbers mean

* **ECE** (expected calibration error): the gap between confidence and accuracy in
  each group, weighted by its size. Below 0.03 is well calibrated for most uses; 0.1
  means the probabilities are off by 10 points on average. With few examples it is never
  near 0: a model that is right exactly as often as it says shows about 0.05 on 200
  examples. `chance` in the result says how much, and what is within it is not called
  overconfident but *Too few examples to tell if it is calibrated*.
* **Gap**: the mean confidence minus the accuracy. Positive is overconfident.
* **NLL**: the validation loss of a classifier (cross-entropy of the true class). A
  confident mistake costs it a lot, so it is the first to rise when the confidence
  outgrows the correctness: an NLL climbing while the accuracy holds is
  overconfidence, not a worse model at answering.
* **Brier**: the squared distance between the probabilities and the one-hot answer;
  between the two in how much it punishes a confident mistake.

## Confidence that outgrows correctness

On the validation set, a long training often goes like this: the accuracy rises, then
flattens; the NLL falls, then climbs back. From that point the training keeps lowering
its own loss by making its probabilities more extreme, not by being right more often.
The widget says from which epoch ("Confidence outgrew correctness from epoch 5").

It is told when the NLL is 10% above its lowest and the rise shows across ten parts of the rows.
When a few rows made most of it, it is a note that says "may have". In 480 trainings on public data
it was told 230 times (each was measured on 100, 300, 1000 and 2000 rows), and the NLL of thousands
of other rows had gone up in all of them. In a model that is still right as often as it says, what
rises is the cost of the few answers it gets wrong, and the finding says that.

Stopping there (early stopping on the validation loss, not on the accuracy) keeps
honest probabilities. So does what follows, which costs no accuracy: when the accuracy was
still rising after that epoch, stopping there gives up what it won since (see [Is it
generalizing?](generalizing.md#the-loss-climbs-and-the-accuracy-too)), and the finding says
so.

## Temperature scaling

Divide the logits by one number `T` before the softmax. It changes no prediction (the
largest logit stays the largest) and only how sure the model is: `T > 1` softens,
`T < 1` sharpens. `T` is fitted on a validation set by minimizing the NLL.

The widget fits it at every epoch and shows what it would give (the dashed lines, and
the temperature chip). To use it:

```elixir
state = Tycho.Axon.model_state(trained)   # trained: what Axon.Loop.run/4 returned
probs_val = Axon.predict(model, state, x_val)
fit = Tycho.Calibration.temperature(probs_val, Nx.to_flat_list(y_val))
fit.t                                   # e.g. 1.8

probs_test = Axon.predict(model, state, x_test) |> Tycho.Calibration.scale(fit.t)
Tycho.Calibration.measure(probs_test, Nx.to_flat_list(y_test)).ece
```

Fit `T` on one set and judge it on another: on the set it was fitted to, it always looks
a little better than it is. `scale/2` takes probabilities (it takes their log as the
logits); dividing the logits of the model's last layer by `T` is the same.

It says "would fix most of it" when the ECE would at least halve, and "part of it" from a
fifth less. When only the mistakes would cost less (a lower NLL at about the same ECE), it
says that. When the best one would make every class as likely, it says that no temperature would
help: the probabilities tell nothing of the answers. In those 480 trainings "most of it" was
true for other rows as well in 94% of the 431 times it was said: their ECE at least halved.

Wrong labels in the validation set look like overconfidence, and a temperature fitted on them makes
an honest model too modest. With 15% of the labels drawn at random, 16 networks with their
confidence within 2 points of their accuracy were all called overconfident, by 6 points. Look at
the labels first when a model seems too sure (`Tycho.Kino.Examples`).

When `T` does not fix it (the reliability bars far from the diagonal in a shape a
single number cannot bend), the miscalibration differs between kinds of examples:
look at it class by class, and at the examples it is most confidently wrong about
(`Tycho.Kino.Examples`, its "Suspect labels" and "Never learned" tabs).

## Answer by answer

An average does not see a rare class. In a public set of card payments, 1 in 600 is a fraud.
To find more of them, a network was trained with a weight of 545 on their loss, which is how
much rarer they are. Over 42,721 payments kept aside its confidence and its accuracy agree:
an ECE of 0.021, well calibrated. When it answers "fraud" it says 70.7% on average, and it is
right 10.2% of the 645 times. So the confidence is also compared answer by answer:

> **Too sure when it answers fraud.** It says 70.7% on average, and it is right 10.2% of the
> 645 times.

It is told of an answer given 10 times or more, 5 points or more from how often it is right,
and by more than chance gives. In 5,760 sets of answers that are right exactly as often as they
say, it was told of 8.

With a weight in the loss (or with copies of the rare rows) this is what to expect: the
network learned the probabilities of the weighted data, where a fraud is as common as the
rest. A temperature does not fix it, as it moves all the answers alike. For two classes, with
the weight `w` on class 1, this takes the weight back:

```elixir
p = probabilities[[.., 1]]
Nx.divide(p, Nx.add(p, Nx.multiply(w, Nx.subtract(1, p))))
```

With weights of 10, 50 and 545, the mean probability of fraud came to 0.16%, 0.16% and 0.18%,
and 0.16% of the payments are. It takes back the weight and no more than that: the network of 545
then says 95.8% when it answers "fraud", and is right 84.7% of the 72 times. The order of the payments does not change, so neither do the
ones found with a [threshold](#from-which-probability-on) that moves along.

Two other things it says of rare classes:

* **Too few followed to judge**: the widget follows 2000 rows by default, evenly spaced, and
  none of the 57 frauds of the validation set was among them. `samples:` takes more, and the
  finding says how many are enough. Or give it rows chosen for it.
* The health panel compares the accuracy with that of always giving the most common answer
  ([Is something broken?](something_broken.md#accuracy-with-a-rare-class)).

Without a weight, the same happens to classes that are taken for one another. A network that
tells what people are doing from the sensors of their phones has an ECE of 0.015. When it
answers "standing" it says 91.3% and is right 77.0% of the time; when it answers "sitting",
82.0% and 96.4%.

## From which probability on

With two classes the answer is yes from 0.5 on, and nothing says it has to be. That is the
right place when the probabilities mean what they say and both mistakes cost the same. A
missed fraud and a customer called for nothing do not. Moving the threshold takes no training:

```elixir
Tycho.Kino.Threshold.new(model, x_val, y_val, classes: ["paid", "fraud"], cost: {50, 1})
```

![The share of the frauds found and the share of the answers that are right, at every threshold](images/threshold.png)

The blue line is the share of the frauds that each threshold finds, the orange one the share of
its answers that are right, and the dashed one is 0.5. Drag the line, or choose it by what a
miss and a false alarm cost, by the share to find, the share to get right, or the share of the
payments there is time to look at. The text says what that threshold does, against the model as
it is, and for which costs a place chosen by hand would be the right one.

Without the widget, choose it on the validation set and say what it does with the test set:

```elixir
best = Tycho.Threshold.choose(probs_val, y_val, cost: {50, 1})
Tycho.Threshold.at(probs_test, y_test, best.threshold, cost: {50, 1})
```

For the payments above, when a missed fraud costs 50 false alarms, on 42,721 of them that
played no part in the choice:

| Trained | Threshold | Found, of 70 frauds | False alarms | Cost |
|---|---|---|---|---|
| as they come | 0.5 | 58 | 8 | 608 |
| as they come | 0.029 | 62 | 51 | 451 |
| with a weight of 545 on the frauds | 0.5 | 66 | 481 | 681 |
| with a weight of 545 on the frauds | 0.92 | 64 | 57 | 357 |

At 0.5 the two networks look like opposites. At their own thresholds they do about the same,
as both put the payments in much the same order. With 70 frauds a good part of these numbers
is luck: over 100 other splits of the same payments, the mistakes of the first cost 442 on
average and not 624, and those of the second 483 and not 750.

* **A weight in the loss is a cost.** With a weight of 50, the place for a miss that costs 50
  false alarms is 0.5, and there choosing won nothing (415 at 0.5, 441 chosen).
* **It is not the count of the validation set.** Where that is lowest is luck when there are
  few frauds. `choose/3` fits a smooth curve of how often each probability is right, and says
  from where to where the best threshold may be: with 57 frauds, from 0.015 to 0.46 (on the
  test set it was 0.019).
* **The average precision** says how well the model puts a class first, whatever the threshold:
  the number to compare two models by, or two epochs, when a class is rare. By chance it is the
  share of the class, here 0.0013. The first network gets 0.88 and the second 0.76.

One class against all the others works too (`class: "melanoma"`). In six trainings, a small
network on the photos of skin below answered "melanoma" for 0 to 3 of the 60 melanomas kept
aside. From the probability chosen for a miss that costs 10 false alarms, 0.06 to 0.12, it
finds 48 to 52 of them, with 156 to 179 false alarms among the other 442 photos.

[`threshold.livemd`](https://github.com/RicardoSantos-99/tycho/blob/main/notebooks/threshold.livemd) does this on made-up payments, with and without a weight in the
loss.

### Of a score that is no probability

A network trained to copy its input, on nothing but normal payments (an autoencoder), copies the
odd ones badly: the error of each row is a detector of frauds that never saw one. That error is
no probability, and a number above 1 is read as a logit, which it is not either: every payment
would be a fraud. `error / (error + 1)` is between 0 and 1, in the same order:

```elixir
error = fn x ->
  Axon.predict(model, state, x) |> Nx.subtract(x) |> Nx.pow(2) |> Nx.mean(axes: [1])
end

suspicion = fn x -> e = error.(x); Nx.divide(e, Nx.add(e, 1)) end

best = Tycho.Threshold.choose(suspicion.(x_val), y_val, recall: 0.8)
Tycho.Threshold.at(suspicion.(x_test), y_test, best.threshold)
best.threshold / (1 - best.threshold)   # the same threshold, as an error
```

Trained for 6 epochs on 199,000 of the normal payments, it finds 46 of the 57 frauds of the
validation set with 527 false alarms, from an error of 3.7 on, and 62 of the 70 of the test set
with 570. Its average precision there is 0.20, against 0.88 for the network above that was shown
the frauds: this is for when there are no examples of them. For the widget, give a function in
place of the model: `fn params, x -> ... end` with the same arithmetic.

## A model with one answer

Of 1003 photos of skin in a public dataset, 67% are moles. A network that calls every one of
them a mole, with 67% of confidence, is perfectly calibrated and of no use. Neither number
says so, and the findings do:

> **The same answer to every example: mole.** All 1003 got it, and 671 are of it: the
> accuracy (66.9%) is its share of the examples, the largest. The answers tell no example
> from another.

More often it is some of the classes. Trained for 10 epochs, a small network is right 68.4%
of the time and never answers melanoma, nor three other classes ("Never its answer"; a class
counts from 10 examples on). Two more trainings of it found 3 and 7 of the 111 melanomas.
Training longer brings some of them back, and a weight in the loss more of them, as a trade:
over 30 epochs, with the square root of how rare each class is as its weight, the share of the
melanomas it finds went from 13% to 56%, and that of wrong answers overall from 28.3% to 34.7%
(3 trainings of each). Which of the two is the better
model is not in the numbers: it is in what a missed melanoma costs, which is what
`Tycho.Kino.Threshold` asks for, without training again.

[`calibration.livemd`](https://github.com/RicardoSantos-99/tycho/blob/main/notebooks/calibration.livemd) shows all of this on a small network that becomes
overconfident.
