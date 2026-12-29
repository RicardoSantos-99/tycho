# Changelog

## Unreleased

* **Conclusions the panels stated and that were not true**, found by building, for each sentence, data
  on which it is false:
  * *nothing serious found* of a model that ends in a softmax over a single output, which answers 1 to
    every row while its loss goes down. Health says it from the first epoch, as critical;
  * *nothing serious found*, in the Diagnosis, when nothing had looked at what the model answers: it
    now says so;
  * Health called *overfitting* a validation loss that rose while the training loss had blown up or
    only bounced, and said of a loss that had stopped where it started that it *may have converged*;
  * the data check called *exact copies*, and critical, the rows of whoever has nothing written (who
    never bought, a blank form), said that a column of 1 or blank *has no information*, that a count
    that starts at 1 was *capped*, and that a feature gave the target away for one row with the
    totals. What a rule gets right with a feature that few rows have is said to be of those rows;
  * Slices, and the parts of a prediction in Regression, wrote the limit of a range rounded, at
    times to the other side of the rows that have it: *x-ege ≥ -0.0151 and y-ege ≥ -0.264: 1149
    examples, 12.2%* was the sentence of 1149 rows, and taken at its word gives 544, with 18.2%. A
    limit is now written with the digits it takes to choose the same rows;
  * of equal rows in a table whose values repeat, the data check said that *chance alone makes* them
    also when some were copies, and that *what tells them apart is not in x* also when their labels
    were wrong. It says what it cannot tell apart, and when equal rows agree on the label no more often
    than any two rows, it asks whether `x` and `y` are in step;
  * Health called *exploding gradients*, and critical, one that grew to 0.76 in a training that was
    learning its rows by heart. Until the loss is halfway back to where it began, it now takes a
    gradient ten times as large as the loss;
  * Slices said that a group got worse *while the average held* when the average had improved, from
    37.6% to 34.0% of errors in 2000 examples, and that the others *improve at its expense*, which it
    does not measure: it now says that they may have, and where to see it;
  * Slices said *no group stands out* of a model wrong in 78% of its answers with five classes wrong
    every time: none can be worse than that by half of it. Near 100% a group is now compared with
    what is left, and the sentence gives the error from which one would have been told;
  * Calibration said of the classes it is too sure of that they are mistaken *mostly one way* without
    having counted, and that more training may settle it also with two names changed;
  * the report of a network of a few million weights drew those of the last epoch alone, and called
    them also *the weights after the 1st epoch*. It has the first, the last and those that
    fit between them, 60 at most, without holding them in memory together; and Histograms opened in the middle of a training names the
    epoch it compares with;
  * Health spoke of rare classes with four as common as one another: of a model right 99.5% of the
    time in training and no better than chance in validation it now says that, and where to look (rows
    out of step with their answers, a validation prepared in another way);
  * Calibration tells two classes of several taken one for the other, where it advised more training;
  * Regression tells a model that goes the other way (a scale from best to worst in one place and from
    worst to best in the other), where it only said that it was worse than the average;
  * the check of the data said *many training images almost the same* where each test image had one:
    now it counts them and shows the pairs;
  * with fewer than 20 validation rows, a validation loss that goes up is a note and no longer
    *Overfitting*; from 20 on (it was 50) the ten parts of the rows tell;
  * two mistakes more than always saying the most common class, in 78 rows, are no longer *worse*, and
    Calibration tells how large an ECE bad luck can make;
  * Overfitting said that the training loss *kept falling* when it had gone up on the way;
  * Slices said that a group *got worse while the average improved* when it went from 74.0% to 73.6%;
  * a measure of each row given to Slices as a group (`by: [{"brightness", values}]`) is cut at its
    quartiles, where each value was a group of its own;
  * Calibration put a class it never answers down to too few examples of it in training when it is as
    common as the others;
  * Slices said *no group stands out* with all 9 examples of a class wrong, or with too few examples
    to find anything, and that the average *held* when it went from 1.0% to 2.7%;
  * Calibration said *well calibrated* of a model 99.9% sure and right 97.5% of the time: it is wrong
    25 times as often as it says, and that is now said;
  * Regression saw nothing in a feature that is one value in most rows (rain, a flag), and gave an
    average that is off as *neither too high nor too low*;
  * Regression said *nothing stands out in the errors*, *no pattern by feature*, of errors that lean
    to no side and are six times as large in a part of the rows (a ship at low speed: an R² of 0.25
    there and of 1.00 at full speed). It now says where they are 2.5 times as large or more, and an
    R² under 0.3 is no longer good news;
  * Regression wrote *52.7 too little where alcohol < .* of errors to the same side in every row, and
    advised a larger network and a longer training for a model that does worse than the average. It
    says how much is off everywhere, where more and where less, and to see first why it knows nothing;
  * of two classes taken one for the other (the columns or the labels in another order), Calibration said
    that the probabilities *tell nothing*: it now says that the opposite of each answer would be right.
    It also advised a temperature and said that none fixes it, of the same model, and took examples of
    one class only for any others. Slices no longer gives good news of a model wrong everywhere alike;
  * Regression read a pattern in the errors of a target that is the same in every example, and advised to cut
    at 0 a model that says nearly all below it. Both are said for what they are;
  * one absurd value, in the target or in the predictions, made Regression say that a good model *says
    about the same for every example*, or that *one that explains 1769443% of the variance could look
    like this by chance*, and that a whole part of the rows was worse. It says that a few examples make
    it so, and which. Slices, in the same case, wrote 5.3 times the average of 285 rows: it now says
    which row has most of that error, and what the slice is without it;
  * the data check read a column of ratings, `{n, 1}`, as classes and did not say so, as it did of a flat
    one. It also asks whether `x` and `y` are in step when the target is a number;
  * Health said *no problems found*, and the Diagnosis *nothing serious found*, of trainings without a
    validation loss, where overfitting cannot be seen. They now say what was not looked for, and so
    does the Data check when there is no test set or no answers;
  * After a checkpoint was resumed, Health, the Diagnosis and the marks of Curves had forgotten what
    came before: a healthy training was *still where it started*, the best epoch was the best since
    then, and an overfitting that went on was marked as passed. They go on with it now, and of a
    recording that has only the second part they say so;
  * Threshold said that whatever a threshold gets is luck of an order with the AUC of chance that is
    right about its surest rows, wrote 100% of 999 in 1000, and gave its range as that of other sets
    of the same size, which vary more;
  * Versus counted groups with the same errors as won, by the last bit of a sum of several runs, called
    *the same* two models that only err the same, and with fewer than 6 groups promised that more
    runs would show a difference;
  * a recording played back right after its training, with widgets open, was recorded into itself
    without end: the replay did not finish and the file grew until the disk was full. What is played
    back is no longer recorded, and a replay first waits for the recording to be complete;
  * a training followed at once by another with the same name could be listed with the ending of
    the second (*halted* for one that completed) and hold its findings;
  * *nothing worrying found* of rows sorted by class, which cost a network 15% of errors instead of
    2%. The Data check now says when the rows come in blocks of one class or in the order of the target;
  * *nothing worrying found*, of a column that is 10 times larger in the test set around the same mean.
    Drift looked at the mean alone. The Data check now says which features spread 2.5 times as much on
    one side as on the other;
  * a validation loss of exactly 0 in some epoch stopped the Health, Diagnosis and Curves widgets when
    it went up later, and `Tycho.Calibration.analyze/1` failed on observations with no `:epoch`;
  * Health called *overfitting*, with a training loss that *kept falling*, networks that had died
    with too high a learning rate: their loss blew up, came down and stayed. The training loss now
    has to go under its lowest up to the second epoch after the best one, by 2%;
  * the Data check gave as the reason of equal rows *so few different values*, of columns that had
    thousands: what makes them is that the values repeat together;
  * Slices said *no group stands out* when what is served badly is more than half of the examples, as
    a slice is at most half. It now tells of the condition where the others are not;
  * the Data check found another share of the classes in random splits, when some classes are very
    rare; and its page called copies, or mislabeled, the equal rows of whom nothing is known, and a
    cap a mass at zero;
  * Calibration said *well calibrated* with 50 of 2000 answers told at 75% and right 10% of the time.
    It names that place now, as the average hides it;
  * Versus said of two models that differ by little that more data *would hardly settle it*, and the
    interval may still hold a large difference;
  * the learning rate finder could not tell a loss that falls from the first rates, as with inputs
    that are not scaled, from one that does not fall;
  * Examples said of a class learned in the last epochs that it was *not learned*, Threshold gave a
    range for other examples from the ones it was chosen on, and says now when the model orders them
    no better than chance, and the straight cut of Embeddings is said to be a quick one: a low
    number does not say that there is no better;
  * with `group:`, the data check said that the classes, a feature or the target differed *more than a
    random split would do*, counting the rows and not the people: in half of the random splits by
    person. A blank name was one more person, on both sides of the split. An id of nine digits in f32
    is another one, and is now refused;
  * *No test row has the values of a training row*, when they held the ids of one with another text;
  * Health said that the loss was *diverging*, or *still where it started*, when the first batch had
    been an easy one (prices, amounts), and that a validation far worse from the first epoch was not
    overfitting: with repeated rows, it is;
  * Performance said that *nothing around the steps is slowing the training down* with up to half of
    the time around them, a bit in each part. It now lists the parts;
  * Versus said that the difference was *about the same everywhere*, and Slices that no group stood
    out, without saying that groups of fewer than 2% of the examples were not searched;
  * 59,998 right of 60,000 read as *1*, a best loss of 0.00003 as *0.0*, and epoch 299 of 300 as
    *100%*;
  * Health said *hardly better than always saying the most common class* of a model right 20% of the
    time among 100 classes, where one answer gets 1%, and called *vanishing* the gradient of a
    network whose loss is nearly gone (a note now, that says so);
  * Threshold said that what a threshold gets *is luck and will not hold on others* of an order that
    a few examples cannot tell from chance, and the same of one that is the opposite of the right one;
  * Examples said of a validation set that most suspect labels *are mistakes of its own*;
  * Calibration said that *the accuracy hides* a class never answered when the accuracy was below that
    of always saying one class, and *well calibrated* of 30 examples: it now says how far off it may be;
  * Performance said that *nothing around the steps* slows the training with up to 20% of the time there;
  * the data check said that the weights on a constant column *are still those of the start*, which is
    so only of a column of 0; and two recordings with the same hyperparameters were said to differ by
    *the seed, the data or the code* also when none had been recorded;
  * causes that were given as certain and are not measured are now said as likely, with what to look
    at if they are not it (Health, Calibration, Regression, Slices, Performance).
* **The data check says when the target is far from the scale a network starts at** (0.975 ± 0.015, or
  prices in the thousands): the same network explained 72% of the variance with it as it was, and 98%
  standardized, and nothing pointed at it. And `inverse:` with the means of all the outputs says which
  one it is given, in place of an error about shapes.
* **The direction of a metric called `distance` is no longer guessed**: it may be how far an agent got.
  It is drawn as *highest*, not best, until `modes:` says it. `edit_distance`, `cosine_distance` and
  the like are still better when lower, and `win_loss_ratio` when higher.
* **A training that raised was said to be running**, for as long as the page was open. Nothing tells
  a widget that the cell stopped on an error, and Progress went on with a green *running*, its clock
  ticking and *left 0:00*; so did the recording of a training that was killed, played back. After 30 s
  without an event, or three times the longest silence of that training so far, it says for how long
  there has been *no news*, with the time up to the last event and no time left. In
  `Tycho.Kino.Runs` the run stays `running` while its recorder is open: the table says when
  something was last written.
* **How a training ended**, twenty ways of it (an error, a killed process, a full disk, a machine that
  goes down) provoked and read in every panel:
  * killed while it was paused, Progress said *paused* for ever, with its clock going on; so it did of
    a pause asked of a training that had raised, and of the recording of one, played back. It says
    *paused* only while the training holds, *pausing…* until the training has seen it, and *no news*
    when its process is gone. The page of `Tycho.Report.serve/2` says *interrupted* as soon as the
    recording does, and how old the last news of a paused one is;
  * resumed from the panel after a long pause, that pause counted as the longest silence of the
    training: one that was killed later was said to be running for three times as long;
  * a training stopped in its first epoch, by a NaN for one, had a report without a word on it: the
    diagnosis and the health were only for those with an epoch. They read the steps too, there and in
    `Tycho.Kino.Runs`;
  * one that raised and was started again, recorded to the same file, was `:stopped`. It is
    `:interrupted`, as the guide says;
  * Health advised `Axon.Loop.early_stop/3`, and a notebook used it, without saying that the panels
    hear of that end only when the loop runs with `Tycho.Axon.run/4`. Progress says it too.
* **Images only alike were said to be the same** in the data check. It compares averages of 8 by 8
  parts of each image: of 3,000 satellite photos it named 28 as copies of a training one, and 2 to 4
  were. It finds the same ones, and says that they look almost the same, and to look at them.
* **The wait for the widgets was told as less than it is, or as nothing.** In Performance, the table by
  epoch could say 0 µs under a chart that showed the wait, and on a very small network it said that
  *nothing around the steps is slowing the training down* with half of the time going to the widgets.
  The two now agree, the finding gives the wait as *or more*, and when a widget was running the
  model for much of the time it says so in place of blaming the computation, or the data. So it does
  of a recording of before, which does not tell. `timing` has that time in `busy`.
* `Tycho.Data` and Slices took the ids of a small vocabulary, or of letters, for measures, and warned of
  extreme values to clip. With `text:`, integers from 0 to beyond 20 are read as ids.
* Health gave two pieces of advice that disagreed when the gradients vanished: a lower learning rate,
  and that it may be too low. The second alert now points to the first.
* **Numbers that meant something else** were shown without a word:
  * Regression, and Slices with `task: :regression`, took a classifier with the class of each row
    as `y`, and compared the probability of class 0 with the number of the class. They refuse it,
    and name the panels for it;
  * Slices with `output:` and several labels a row compared a probability with a 0 or 1 as if it
    were a number. It is refused, with how to look at one label;
  * Labels took the scores of a distance or an error (never below 0, some above 1) for logits, with
    every label answered in every row. It says so. One label may come as `{n}`, as in the others;
  * the table of Compare had, as the best loss of a run, the lowest of its steps, in bold when it was
    the lowest of all. That of a few rows is lower the smaller the batches are: between runs with
    batches of 32 and of 512 rows, the bold was on the worse one in 11 of 18 pairs. The last and the
    best are now those of the epochs, as in Runs and in the report, and a run in its first epoch is
    not compared;
  * the training loss after a huge one. Axon keeps one mean of all the losses since the start, in 32
    bits, and Tycho reads from it the loss of the last steps: after one batch with a wrong number, or
    a first epoch with too high a learning rate, the losses that follow are smaller than the rounding
    of that mean. Progress, Curves and Compare then kept the last loss they could read as if it were
    the current one (901,201 where it was 0.3), Health spoke of it, and the recording had it as the
    best. A loss is now given only when the rounding is at most a tenth of it, from more steps when
    it takes more. When it cannot be read, all of them say the limit it is below ("< 13"), a run has
    no best loss, and Health has a new warning, `unread_loss`. The event carries the limit in
    `:unread`;
  * the loss of an epoch that got no batches was 0.0, as of a training that learned everything: that
    is what Axon has before the first one, and it happens when the data can be read only once. Such
    an epoch has no training metrics, and the log says why;
  * at the first step whose loss was NaN, the loss sent was still a number, the mean of all the ones
    before it. It is NaN from there;
  * a learning rate lowered by `Axon.Loop.reduce_lr_on_plateau/3` was not told: Progress went on
    showing the one it started with. It is a `:change` event as those asked of `Tycho.Control`, and
    the curves have a mark for it;
  * the last line of `Tycho.Terminal` gave the best of all the trainings with the name of the one that
    ended ("best val_loss 0.60" of one that never went below 1.74), and its drawing of the losses
    and its time left mixed them too. Each has its own;
  * of a training that goes on from a checkpoint, Progress said epoch 0 until its first epoch ended,
    Curves and Compare counted the epochs "without improving" from one it had not kept and lost a
    last value that was NaN, and the replay of its recording kept the learning rate of the session
    before;
  * Health waited one more step to say that a loss diverges when the third high one in a row was
    also a hundred times the first, and said nothing when the training stopped there;
  * Labels, of a model with one class for each row, said to change the softmax and to keep it. It
    says to keep it;
  * Health advised a higher learning rate next to a warning that it was too high. It says another;
  * `Tycho.listen/3`, `Tycho.Selection.link/2`, `Tycho.Attention.normalize/2` and the explainers of
    `Tycho.Attribution` ignored an option they do not know. With `rnu: "a"` in place of `run:`,
    every training was heard. They refuse it, as the others do.
* **A model with several inputs** was read by the shape of its input alone, and `Tycho.Axon.attach/2`
  could not tell what it answers. A recommender (a user and a film) that predicts a rating of 1 to 5
  with `predictions: true` stopped at the end of the first epoch with "a class is 5, and the model
  gives 2". Its predictions are now sent as numbers, for Regression and Slices, and:
  * `predictions: [inputs: rows]` takes the rows to send with them, a tensor with the inputs side by
    side, where only `inputs: true` was taken, for one input;
  * Embeddings, Conv and Histograms take the map of inputs, `%{"user" => users, "film" => films}`.
    Embeddings has each input as a layer and names the values of a row, Conv shows the picture that
    the first convolution reads. A missing input, or one of another shape, is said by its name;
  * Attribution, given a function that looks up ids, says what to do in place of an error of the
    compiler, says that a number is no class, and no longer writes "output 0 of null".
* **Histograms has the activations of any Axon model** given `inputs:`, where it had only those of a
  chain of dense layers: convolutions (a unit is a channel, dead when it is zero all over every
  image), embeddings, branches. They are computed at every epoch, so for a large network give fewer
  `samples:`, or no `inputs:`, if the panel falls behind.
* **Health finds the dead neurons of any Axon model** given `model:` and `inputs:` (a tensor, or the
  map of several inputs), where it said nothing of a model that is no chain of dense layers. In a
  convolution it counts channels. A ReLU after a normalization counts too, here and in Histograms.
  Of a large network it looks at some of the rows, and says of how many. Inputs that such a model
  does not take are now an error, where they were ignored.
* **`Tycho.Loop` has the flight recorder** of loss spikes, with `flight: true` in `new/3`. Give
  `step/3` the batch and the weights the step started from, and `Tycho.Kino.Flight` tells which
  examples made the loss jump. Its `model:` can be a function of the weights and the inputs, and
  with a loss that is a function too it does not need Axon.
* **`Tycho.Data.check/3` notices a 0 that is no measure**: a blood pressure, a cholesterol, of 0 in a
  column where nothing is near it and the others are far. It is a note, as it may be a real 0; the
  0 of a house without a garage is not told.
* **A large network with short epochs filled the memory.** Health and the Diagnosis took two seconds an
  epoch to measure the change of 17 million weights, and those of every epoch waited in their queues,
  67 MB each, with no limit. With EXLA the change is now measured there, some 60 times faster, and at
  most 256 MB of weights wait for a panel. Past that an epoch comes without its weights: the change is
  told by epoch, and `Tycho.Kino.Examples` says how many it did not see.
* **Recording a large model** compressed its weights, a second for each 30 MB, to spare 7% of the file:
  with 17 million weights and epochs of a third of a second the memory grew by 67 MB an epoch, and the
  training, once done, waited over a minute. They are now written as they are (82 s became 11, and the
  report of that recording 6 s where it took 48), and with a slow disk the training waits when 256 MB
  have not been written. 0.4.0 reads these recordings too.
* **Photos of 224 by 224.** `Tycho.Kino.Confusion`, `Examples` and `Embeddings` prepared the pictures in
  plain Elixir, 13 to 19 s for 200 photos: with EXLA it now takes 0.3 s or less. And when the pictures of
  all the rows are too much for a page (2,000 of those photos were 400 MB) they are sent smaller.
* **Many rows and many classes.** With `inputs:` of 200,000 rows Health fell 18 s behind at each epoch,
  and now takes 0.5 s with EXLA. `Tycho.Kino.Slices` refused the numbers of more than 50 classes, taking them for
  amounts, though the model gave one probability for each. `Tycho.Data` says when it reads as amounts
  whole numbers that may be those of classes.
* **Trainings of thousands of short epochs**: with EXLA, and the rows in Nx's own backend, the panels
  predicted with the code meant for when nothing compiles. In 5,000 epochs of 5 steps with 14 panels
  open, the training took 117 s where it took 175, and `Tycho.Kino.Examples` was done 2 s after it
  instead of 58. That panel also waits longer between two analyses the longer they take, and sends a
  page that opens 500 of the epochs at most (what it says is still of all): the report of that
  training went from 44 MB to 10.
* **Slices is up to 29 times faster when the answer is a number** and there are many columns. With
  3,060 rows of 81 columns it took 19 seconds at each epoch, 86 with `group:`, and was still behind
  long after the training had ended. It takes under 3, and finds the same slices.
* **A panel that got no weights** (`params: false`) said that the training "ended before the end of
  its first epoch", of one that had ended them all. It says that no weights were sent, and where to
  ask for them. So does Examples of a training that predicts a number.
* **Slices warned of the ends of a target.** For a rating of 1 to 5, "Served worst by target: 1" was a
  warning for any model: one that says all that can be known has its largest errors there too. It and
  a value of the target that got worse are now notes, with what they mean.
* **Curves and Compare are redone**, as panels of their own instead of Vega-Lite charts:
  * controls on the panel: by step, by epoch or by time, the smoothing (Curves had none),
    a log scale, and a zoom by dragging over a chart. The new `by:` picks the axis they open
    with, and `smoothing:` is an option of Curves too;
  * the validation is a curve with its epochs, over that of training in the same chart, and
    its best epoch has a ring. In Compare it was loose points;
  * a learning rate changed while it trained, a breakpoint, a fork, and the alerts of
    `Tycho.Health` that the metrics alone tell are marked where they came;
  * the table of Compare has a column per hyperparameter that differs, sorts by any
    column, has the best values in bold, and picks out or hides a run;
  * a training that goes on from an epoch (resumed from a checkpoint) keeps what came before
    it, and the epochs that come again take the place of those there were;
  * a page opened during the training gets every point.

  The options they had are the same. `new/1` returns the widget, where it returned a layout of
  charts.
* **A panel for forecasts** (experimental), `Tycho.Kino.Forecast`, and `Tycho.Forecast` without a
  notebook: for a model that predicts the next values of a series:
  * its error at each step ahead and at each epoch, its forecasts over the actual values, and one
    forecast at a time, with what was known when it was made;
  * the comparison with answers that need no model: the last value, the value of a season before
    (its length is found), or a forecast you give. A difference is claimed only when it is larger
    than chance makes with windows that overlap;
  * in words, inputs that have the answer, a model that repeats the last value, errors that lean
    to one side, drift, or come back at the same point of the season. They are in
    `Tycho.Kino.Diagnosis` too.
* **A panel for several labels a row** (experimental), `Tycho.Kino.Labels`, and `Tycho.Labels`
  without a notebook (a film that is a drama and a romance):
  * a table with how well each label is told, found and right, and by epoch. A click on one opens
    what each threshold would find, and the rows where the model is most surely wrong;
  * a threshold for each label (`Tycho.Labels.thresholds/3`): of 18 film genres, 5 were never
    answered with 0.5 for all;
  * in words, labels that are never answered or told no better than by chance, far fewer labels
    than there are, and a model that ends in a softmax. They are in `Tycho.Kino.Diagnosis` too;
  * from what a training sends, in Elixir (`predictions:`) or in Python (`run.predictions`, and the
    callback of the Hugging Face Trainer), without the model: `Tycho.Kino.Labels.new(run: "films")`,
    and in the report of a recording. Each epoch gets the `validation_f1` and the
    `validation_average_precision`.
* **A panel for anomalies** (experimental), `Tycho.Kino.Anomaly`, and `Tycho.Anomaly` without a
  notebook: for a model that copies its input (an autoencoder), on tables, series and images:
  * the error of each row, with a threshold to drag, and what it flags. It is chosen by a goal, or
    by how many rows can be looked at when no anomaly is known;
  * which columns are copied and which are not, and the rows copied worst, each with the values
    that do not fit next to their copies;
  * with some anomalies at hand, how well they come first at each epoch, next to an answer that
    needs no model: how far each row is from the mean;
  * in words, anomalies that do not come first, or that the distance from the mean tells as well;
    rows that make no sense (each column shuffled, `Tycho.Anomaly.shuffle/1`) copied as well as
    the real ones; an error that is of one column. They are in `Tycho.Kino.Diagnosis` too;
  * from what a training sends, in Elixir (`predictions:`) or in Python (`run.copies`), without the
    model: `Tycho.Kino.Anomaly.new(run: "payments")`, and in the report of a recording. The errors
    are sent, not the rows nor their copies. Each epoch gets the `validation_auc` and the
    `validation_average_precision`.
* **"The training lowers another loss than the one it was given"**, a critical alert of
  `Tycho.Health`, and a warning in the log as the training starts: Axon up to 0.9 forgets the
  `sparse: true` of `categorical_cross_entropy` when the model ends in a softmax, and the model
  learns to answer all the classes alike, with no error raised.
* **A pause shows wherever the training is followed.** Asked on the machine that trains, it did not
  show to who followed the training from another, nor in the page of `Tycho.Report.serve/2`. The
  training now sends a `:change` event as it is held (`:pause`) and as it goes on (`:resume`), with
  Axon, with `Tycho.Loop`, by hand (`Tycho.Control.check/1`) and in Python, and the page in the
  terminal says it too. `Tycho.Run` has `paused`.
* `Tycho.Slices` warns of rows that go together (a game, a patient) when nobody gave `group:` by
  whole blocks of rows, as `Tycho.Versus` does. It compared each row with the next one only: of 22
  slices that chance alone made, with 40 rows to a game, 4 came with the warning, and now all do.
  In `Tycho.Slices.observe/2`, `alike` is `%{size: rows, ratio: r}` or `nil`, and no longer a
  correlation.
* `Tycho.Data`: a series of one channel (a sound, a sensor) is judged as one measure. "Extreme
  values" named each step apart, over five thousand of them for spoken words that had nothing
  wrong; now it tells the few rows that go far from the others, if any, and at which step.
* `Tycho.Kino.Performance` counted a computation of a widget only as it ended: one that lasted
  many steps of the training (the projection of `Tycho.Kino.Embeddings`, 290 ms) looked free. It is
  now seen in all of them: in two trainings it cost 38 and 11 ms an epoch, of which 21 and 11 are
  told, and 1 and 2 were.
* **Models of text that answer at each place**, with the targets as indices (`{n, length}`): Health
  compares their accuracy with always giving the most common word. It said nothing of one that
  learned nothing.
* Many classes (the characters of a text, say): `Tycho.Kino.Slices` draws the groups that are surely
  the worst, those its findings name, where classes of one or two rows, all wrong, took all the
  places. `Tycho.Kino.Attribution` lists the 12 likeliest classes, the true one and the one
  explained, not all of them. And a name that is only punctuation is quoted in what the
  panels say.
* **Several labels a row** (columns of 0 and 1, more than one of them 1):
  * `Tycho.Data` looks at them: labels that no training row has, that all have, that are always in
    the same rows, too rare, or missing from the test set; shares that differ between train and
    test; a feature that gives one away. It only looked at `x`;
  * the validation accuracy is no longer measured with `Axon.Metrics.accuracy`, which compares the
    most probable label with the first of the row and counts any other as a mistake. A warning says
    so once, and what to measure instead; asked for by name in `metrics:`, it raises;
  * `Tycho.Slices` said the mean absolute error of the first label, as if it were a number: it
    asks for one label at a time, as the confusion matrix does (with `output:` it still does);
  * `Tycho.Regression` and `Tycho.Forecast` say that targets of only 0 and 1 look like labels, and the
    first no longer advises the log of such a target.
* **A score that is no probability** (the error of an autoencoder in each row, a distance):
  * `Tycho.Threshold` put the rows in the order of their probability, and in f32 that of every
    logit from 17 on is 1: the rows a model is most sure of were all alike, and the average
    precision was wrong (0.131 for 0.154 in a detector of frauds). The order is now that of
    the logits;
  * a column of numbers none below 0 and some above 1 is still read as logits, and now that is
    said (in the panels of the threshold, the confusion matrix and the calibration, and in a
    warning elsewhere) with what to give instead: `score / (score + 1)`. So does the error of `probs=` in Python, which advised `logits=`.
* The confusion matrix says when the rows it looks at have hardly any of a rare class, and how many
  to ask for. Embeddings shows, next to the accuracy of a straight cut, what always saying the most
  common class gets.
* `Tycho.Data` no longer asks for one column of `y` at a time when `y` is `x` itself.
* `Tycho.Data`: in a feature that is mostly one number (ratings of who saw few films, counts of a
  rare word), every other value was called extreme. Those far from its other values are.
* **Performance tells the wait for the widgets apart.** Several run the model after each epoch,
  and the device does one computation at a time: on a small network a step took twice as long with
  them open, and Performance and Diagnosis called it a wait for data, or a slow computation. It is
  now a part of its own, with what to do about it, and `timing` has it in `widgets` (seconds).
* `Tycho.Data` advised to divide by the largest value also inputs that go below 0: of a spectrogram in
  decibels, by 0. It now says to take away the mean and divide by the standard deviation, and
  leaves alone inputs a few units wide, such as the logarithm of a spectrogram.
* `Tycho.Slices`: the epochs of "got worse while the average improved" were counted from 0, one less
  than those on the chart. The group it names has its line even when it is not among the 8
  worst, and the uncertainty of a rate stops at 100%.
* **No widget needs `kino_vega_lite` any more**: `{:kino, "~> 0.19"}` is enough. `Tycho.Kino.LRFinder` and
  `Tycho.Kino.Boundary`, the last two that did, are panels of their own. The finder draws, once
  the test is over, the curve its suggestion was read from, and shows the test to a page opened midway.
* **Embeddings is about four times faster on wide networks with EXLA**, and a page opened
  during the training no longer waits for the epoch being projected: the layers go out one at a
  time, the one on the screen first. On a U-Net of 20 layers of up to 32 768 values, a page
  waited 15 s to open at the first epoch, and waits 2 s.
* **A training in Python says as much as one in Axon** of its time, its layers and its classes
  (the `tycho` package, and by themselves the callbacks of Lightning and the Hugging Face
  Trainer):
  * `Tycho.Kino.Performance` has the time of its steps, the wait for data (`for batch in
    run.data(loader)`), the validation, and the memory. On a GPU, a wait counts as data only
    when the device had nothing left to do;
  * `run.start(model=model)`: the norm of the gradient of each layer and how much its weights
    changed, in `Tycho.Kino.GradientFlow` and in the alerts of `Tycho.Health` (vanishing,
    exploding, stopped layers, NaN). `optimizer=` takes a list, for a GAN. And how the weights
    and gradients of each layer are distributed, in `Tycho.Kino.Histograms`;
  * and where the first NaN was born: the step, and whether it was in the gradient, with a loss
    that was still a number (float16, a square root of 0), or in the loss (the batch, a
    logarithm of 0). It costs about 0.1 ms a step;
  * `run.start(validation_labels=y)`: Health says when a classifier is hardly better than
    always giving the most common class;
  * `run.epoch(validation_loss=losses)` takes the loss of each row, and draws their mean;
  * what the alerts and Performance advise names PyTorch's functions, not Axon's.
* **The widgets that look at predictions work without the model**, on what the training itself
  answers: `run.predictions(y_val, logits=..., inputs=x_val)` in Python (`values=` of a model
  that predicts numbers), and by themselves the callbacks of Lightning (a `validation_step` that
  returns its logits) and the Hugging Face Trainer (one with `compute_metrics`):
  * `Tycho.Kino.Confusion`, `Calibration`, `Threshold`, `Slices` and `Regression` have a
    `new/1`, with no model and no data, and `Tycho.Kino.Examples.new/1` takes its examples
    from the same predictions when the training does not send any;
  * the rows are sent once, as tables, images or texts, so that a click shows them and Slices
    finds where the model fails. The callbacks send them when asked, with `inputs=True`: the texts
    or the images of the validation set;
  * of a segmentation or a tagger, `run.predictions(masks, logits=logits)` takes the answers as
    PyTorch has them, one for each pixel or token. The accuracy and the `validation_iou` are of
    all of them, but those to be ignored (255, or below 0), and some thousands are sent: enough
    for the rarest class to be seen. The callbacks send these too;
  * `Tycho.Axon.attach/2` sends them with `predictions: true`, those of the validation rows, so that
    the report of a recorded training has these panels, and what they find;
  * `Tycho.Predictions` sends the same from a loop in Elixir, and reads them back from a
    recording. The report and the runs table open these panels for a run that has them, and the
    report's diagnosis has what they find.
* **`Tycho.Predictions.measure/2`**: the accuracy and the overlap (IoU) of each class, of answers for
  each row, pixel or token. `Tycho.Predictions.emit/3` takes an answer for each pixel or token too.
* A model that answered NaN could pass for a good one in a training in Python: the
  `validation_accuracy` of `run.predictions` took NaN for the first class. It is now never right.
* **Columns of categories are told by their names**: `categories: %{"marital" => ["Married",
  "Single"]}` says what the numbers of a column stand for. `Tycho.Slices` then looks at each
  category ("marital = Married") and not at ranges of codes, `Tycho.Regression` tells which ones
  its errors follow, and Confusion, Examples and Regression show the names in their rows. From
  Python, a pandas table with columns of texts has them by itself.
* **A training that was cut and goes on from a checkpoint is one run**, when it is recorded in the
  same file under the same name, from Elixir or from Python (`run.start(epoch=...)`, and the
  callbacks by themselves). It was two: the report of the second had half of the epochs, and
  its best one could be in the other half. The table, the report, `Tycho.diagnose/2`,
  `Tycho.Checkpoint` and `Tycho.Runs.replay/2` read all of it, with an epoch that was done again
  as it was the second time. A checkpoint in the middle of an epoch will do (`step=` in Python).
  `Tycho.Run` has a new key, `:parts`.
* Recording to a file damaged in the middle could erase the rest of it: once in some 250 times,
  what was left of a frame there looked like a last write that was cut, which is taken off
  before anything is appended. It is now always refused, as it was the other times.
* A training that never says it starts (a loop by hand that sends only its epochs), run after
  another one, was drawn over it. Its epochs going back now tell it, in every widget.
* The callback of the Hugging Face Trainer counted the epochs and the steps from 0 again when the
  training was resumed from a checkpoint (`resume_from_checkpoint=`).
* `Tycho.diagnose/2` on a recording reads the predictions it has: it said "Nothing serious found"
  of a classifier whose report showed that it was overconfident. `Tycho.Predictions.read/2` takes
  a run of `Tycho.Runs.list/2` too.
* The charts of the report have a log scale, on from the start when the first values of a loss are
  so far above the rest that it would be drawn as a flat line. On a log scale, there and in Curves
  and Compare, the smoothing is of the logarithms.
* The report marks what was changed while it trained (the learning rate, a breakpoint, a fork) on
  its charts, as Curves does. `Tycho.Run` has a new key, `:learning_rate`.
* The report left out what its panels find in the predictions when anything else (a loss spike)
  had been found during the training.
* **What a model generates, from the training itself**: `run.samples(images_or_texts)` in Python and
  `Tycho.Samples.emit/2` in Elixir send the drawings of a GAN or of a diffusion model, or the texts
  of a language model. `Tycho.Kino.Samples.new/1` shows them without a function, the recording and
  its report keep them, and `Tycho.Samples.read/2` gives them back.
* **"The samples are all alike"**, an alert of `Tycho.Health` for a GAN that collapsed to one drawing or a
  model that answers the same to every prompt: the losses of the first look as those of one that learns.
* **A training followed in the browser, with no notebook**: `Tycho.Report.serve/2` gives a page
  with the report of a training that goes on with it, with Pause, Stop and its learning rate, which
  can be halved or doubled there. The reader stays where
  they were, and once they press something in it, it waits until asked for what is new.
* **`tycho.find_lr`**: the learning-rate range test for PyTorch, with the rule of `Tycho.LRFinder` and
  its warnings. The model, the optimizer and the random generators are put back as they were, so
  the training after it is the one there would have been. It draws its chart in Jupyter, in an HTML
  or SVG file, or, as it runs, in `Tycho.Kino.LRFinder`.
* **From a shell**: `mix tycho watch`, `report`, `diagnose` and `runs` (`Tycho.CLI`). The Python
  package has the same as the command `tycho`, which needs Elixir installed and no project.
* **Python: a Stop ended only the epoch** in a loop written as the guide had it: the loop of the
  batches ended, that of the epochs did not, and each of the epochs left trained one step more. The guide
  and the package's page now end both, and a training that goes on after a Stop is told so.
* `Tycho.Calibration` finds the temperature in about 6 passes over the examples instead of 42. Where
  every class is as likely as the others in every example, it is 1 (it was arbitrary).
* **"The validation is far worse from the first epoch"**, an alert of `Tycho.Health` for what overfitting
  does not explain: a validation of another time or place, or a model that answers otherwise in evaluation
  than in training. Of 1200 trainings recorded from their first epoch, 8 have it, all with a reason. It came from an
  LSTM with dropout on a Mac's GPU, which PyTorch 2.5.1 trains as another network than the one it evaluates.
* Python: a training that reports several losses and no `loss`, on a GPU, was told that 73% of its time
  went to Tycho. It was the wait for the GPU, which is of the steps: Tycho took 0.2%.
* Python: `run.epoch()` has the mean of every metric given to `run.step`, where it had that of the
  loss alone (an epoch of a GAN had no metrics).
* **Images whose channels were read in the wrong order are told**: a reshape where it takes a
  transpose scrambles every picture, and nothing fails (a small ResNet still got 58% of CIFAR-10
  right, and 80% once they were read as they are). `Tycho.Data.check/3` and `Tycho.Kino.Data` say it, and so does the diagnosis of a
  training in Python that sends its images. In 800 batches of CIFAR-10 and DermaMNIST read wrong,
  either way, it was told every time, and never in the same 800 read right.
* The very large updates of a first epoch are no longer an alert of `Tycho.Health`: many steps
  from small random weights change them by half, and there is no loss before it to compare with.
* They are one when the validation loss stands still and the mean of the training loss only
  leaves its first steps behind: a small GPT whose learning rate was 300 times too high had no
  alert at all.
* A recording with the weights of a model, made with an older version of Nx, could not be opened
  with a newer one and EXLA (`key :donatable? not found`).
* The long names of a transformer's layers ran over their charts in `Tycho.Kino.Histograms`.
* `Tycho.Kino.Examples` says, of rows sent to be evaluated on, that most of its suspect labels
  are mistakes of the model: it did not train on them.
* Python: `trainer.evaluate()` after `trainer.train()` warned that Tycho's run was over.
* `Tycho.Kino.Examples` named the epochs left out for a NaN counting from 0, and a page opened
  right after an epoch lacked its categories for a moment.
* The labels under the curves of `Tycho.Kino.Threshold` overlapped near 0 and 1.
* Epochs are counted from 1 in everything a person reads: the panels and their charts
  (Runs, Report, Flight, Health, Calibration, Slices, Regression, Threshold, Examples,
  Performance, Progress, Diagnosis, Fork, What if), the alerts, the findings and the log.
  The terminal already did. The events, `Tycho.Checkpoint.load/2` (`epoch:`) and `Tycho.Fork.fork/3`
  (`at:`) still count from 0, as Axon does: a checkpoint shown at epoch 4 is `epoch: 3`.
* A training that ends before the end of its first epoch no longer leaves nine panels
  waiting for it (Histograms, Gradient flow, Confusion, Decision, Examples, Calibration,
  Threshold, Slices, Regression): they say that it ended, until another training starts.
* Compare colors its runs as the other panels do (their eight hues, then the same eight
  lighter), so that a run has one color everywhere. It used Tableau's twenty, which
  differed from the fourth run on.
* The 3D views (Search, Embeddings, Landscape, Sharpness, Race) leave out a tick that
  would touch another label: the ends of two axes could meet at a corner ("0.11.0e-4"),
  and an axis name could cover its own ticks.
* Health, Curves and Progress say which training they show when others came before it (a
  recording of several replayed, or trainings in a row): the earlier ones are not in them,
  and a NaN in one of those went unsaid. Health also names the run it shows.
* The runs table shows a float hyperparameter to four significant digits (a search drew
  0.0036178211394820557), the whole value in its tip; its chart puts a single epoch in the
  middle in place of adding an epoch that is not there.
* `Tycho.Kino.Diagnosis` lost what was reported before the training (the check of the data)
  as soon as it started, since 0.4.0; the recording and `Tycho.diagnose/2` had it. It stays
  now, and the check made for the next training while another is shown waits for its own.

* `Tycho.Kino.Slices` says why nothing was searched: rows that are images, ids of words, columns with
  no names, or a training that did not send its rows. It gave every one of these reasons at once.
* `Tycho.Data.check/3` finds the numbers that stand for a missing value: -999, 99999, -1 where the
  others count from 0, or one repeated far from all the others. In 1669 columns of real tables it
  names one, the 99999 of a census.
* `Tycho.Loop` sends what `Tycho.Axon.attach/2` does of the time, the gradients and the
  validation, so that `Tycho.Kino.Performance`, `Tycho.Kino.GradientFlow` and the checks of
  `Tycho.Health` work on a hand-written training:
  * its steps are timed by `Tycho.Loop.step/2`, with the getting of their batches; the new
    `Tycho.Loop.data/2` tells the two apart. `Tycho.Performance.summary/1` has `:split` and, in
    `:shares` and `:seconds`, `:rest` (what the function does after its last step);
  * `gradients:` in `Tycho.Loop.new/3`, a function of the state;
  * a `"validation_loss"` that is the loss of each row goes out as their mean, and tells
    overfitting from a rise that a few rows explain;
  * `validation_labels:` in `Tycho.Loop.new/3`, for Health to say when a classifier is hardly
    better than always giving the most common class.
* A training with several losses and none called "loss", as a GAN, was told by Health to name
  one of them, which has a healthy GAN reported as stuck. It says now that they are checked for
  NaN only, and why to leave it so. The guide on training without Axon has a GAN.
* Curves and Compare draw what a training reports only at the end of its epochs: a
  `Tycho.Loop` that does not call `step/2` had no training curve in either (and in Compare
  its validation points were all at step 0), and a score of its own was in neither. Compare
  names the metrics there are when no run has those it draws.
* What if: when no branch reports the metric (no "loss" in a GAN), it names those they
  report, where it said that the change could not be told from chance. When the metric did not
  move and others did, it says that, not that the change did nothing. The result has
  `:reported`, `:moved` and `:chance`.
* Targets with an answer for each position of a row (the pixels of a mask, the words of a
  sentence), and models that give one:
  * Slices, Regression, Embeddings and `Tycho.Versus.models/4` measured the first of them, the
    corner pixel, and showed its result as that of the model. They refuse now, as the other
    panels that take one answer per row do, and the message says what to do. `output:` still
    picks one;
  * the validation `:accuracy` of `Tycho.Axon.attach/2` is over the positions, where it raised
    at the end of the first epoch, and `meta.baseline` is sent for them: Health says when a
    network of masks is hardly better than background everywhere;
  * Conv shows the maps without a prediction, `Tycho.Data.check/3` says what the targets are,
    and there is a guide, "One answer per pixel".
* Health tells an overfitting from batch norms that never update their averages
  (`stuck_averages`): Axon 0.8.1 and 0.9.0 lose them in a model with a connection that skips
  layers, when the branch is given before it, and the validation loss goes up for that alone.
* Models that predict several numbers a row (the next 24 hours of a forecast):
  * `Tycho.Kino.Regression`, `Tycho.Regression.find/4` and `Tycho.Regression.track/4` measured the
    first of them alone and showed its result as that of the model. They say which one they are of,
    and how the others do: a chart with the R² of each, `r2_by_output` in the metrics, and a warning
    when some are hardly better than always saying the average. `output:` picks another;
  * `Tycho.Kino.Slices` and `Tycho.Kino.Embeddings` say which one theirs is;
  * `Tycho.Kino.Attribution` took them for classes. With their targets as `y:` it explains the
    number that `output:` picks, and names it;
  * `predictions:` in `Tycho.Axon.attach/2` refuses them in words and says what to use;
  * the guide "When the target is a number" has a forecast: the error by group, and the comparison with
    last week's values.
* `Tycho.Regression.metrics/2` says what it takes when it is given tensors.
* **Three sentences on a table that were not true**:
  * Performance said that the training had waited for the widgets *1.4 s so far*, *in all*, of one held
    another 10 s at its end by the widgets that had not handled its epochs yet. That wait comes after
    the last epoch and in the time of none: from a second on it is now a finding of its own, also in
    the Diagnosis and in the recording, and the other one says up to which epoch it counts;
  * with the rows sorted by class, Health said that the network *no longer learns* and to start again
    with a lower learning rate. The same network learned as well as a new one once the rows were
    shuffled, and with a lower rate it went on failing. Of a loss that had gone well below its start
    and jumped back, it now asks first whether the rows are shuffled;
  * Health said of layers with no gradient that they *no longer learn* while their weights changed by
    half in an epoch: it is measured on a few rows, and others still reached them. It now says so.

## 0.4.0 (2026-12-21)

Every widget and analysis was checked again on real trainings, in a real Livebook. Worth
updating mainly for the widgets: two trainings at once were mixed in most of them, a page
opened in the middle of a training could repeat epochs or miss some, and a training that
became NaN left several panels wrong or stuck.

Before updating: Tycho now needs Nx 0.13 and, for the Axon loops, Axon 0.8 or later.
`Tycho.Axon.attach/2` raises on options it used to take silently (and on a loop it is
already attached to), and `Tycho.Control.request/2` on an action it does not know.

* Tycho now asks for Nx 0.13 or later (it accepted 0.9) and Axon 0.8 or later (it accepted
  0.7): the older versions were never tested. The CI runs Nx 0.13 with Axon 0.8 and the
  newest releases, Nx 1.1 with Axon 0.9.
* A page opened, or reloaded, in the middle of a training could show epochs twice ("11
  epochs" of a training of 8): `Tycho.Kino.Calibration`, `Conv`, `Examples`, `Slices` and
  `Regression` send their epochs in groups, and those of the group on its way were already
  in what the page opened with. Each epoch is now there once, in every panel that keeps
  its epochs. A training loop of your own that repeats an epoch number without a new
  `:start` shows the last one of each number.
* And it could miss some: Livebook drops what a widget sends to a page that has not got the
  widget's state yet (up to 15% of the openings, at 10 events a second). An epoch was then
  missing from that page, or the end of the training. In the first seconds of a page the
  events now also go to it by the way the state goes. The charts drawn by Kino.VegaLite
  (`Tycho.Kino.Curves`, `Boundary` and `Compare`) can still miss a point: opening the page
  again brings it.
* `Tycho.Kino.Landscape` and `Sharpness` colored the runs in alphabetical order, and
  `Compare` in the order they came: on one page the same run could be blue in one and
  orange in the other. All three now go by the order the runs came.
* `Tycho.Kino.Flight` opened on the last spike, and in a training with more spikes than
  the recorder keeps (`keep:`) that one has no batch to take apart. It opens on the last
  one that has.
* Two trainings at once under the same name, or both without one, were taken for one in
  the widgets that follow one training: their epochs were mixed in the same charts. They
  are now told apart by the process that trains them: a widget follows one, leaves the
  other out and says so ("a trains twice at the same time"). Trainings relayed from
  Python come through one process, and still need names of their own.
* `Tycho.Kino.Calibration`, `Threshold`, `Slices`, `Health`, `Examples`, `Performance`,
  `Diagnosis` and `Regression` listened to every training at once: two at the same time
  gave one panel of both (40 epochs for two trainings of 20). They now follow one, as
  the other panels do, and say which one they leave out. `Tycho.Kino.Progress` also
  leaves out a second training under the name it shows.
* `Tycho.Kino.Compare`: two trainings at once under one name were drawn as one run, with
  the epochs of both; each now has a line, the second as `"a (2)"`. With several runs at
  once, the table could also end on an older state than the last epoch.
* `Tycho.Kino.Generations`: once the evolution it showed ended, it took up another one
  that had been left out, halfway through. That one now stays out until it starts over.
* `Tycho.Kino.LRFinder`: two range tests at once were drawn on one chart. It now follows
  one, and says it leaves the other out.
* `Tycho.Seeds.run/3`: two comparisons at once without an `:id` heard each other's runs,
  and their results mixed both. Their run names now differ, as those of two searches do.
  Two searches, or two comparisons, at once under one `:id` crashed with a `MatchError`
  or heard each other: they now raise a clear error. `Tycho.listen/3` called from two
  processes at once with one id could crash: the last one stays.
* `Tycho.Race`: a run was stuck when it settled, and its kind came from the sign of the
  curvature alone. A run that only slowed down, SGD or Adagrad crawling along a flat
  valley, LAMB with its steps shrinking near the origin, or Adam pressed against a slope
  on Beale's function, was called stuck in a local minimum or at a saddle, with a
  gradient up to 2.3: in two sets of 495 races, 16 of the 94 runs called stuck and 30 of
  the 108. A run is now stuck only where the slope is zero (one Newton step from its last
  point stays within the tolerance), and otherwise still moving: given more steps, they
  move on (on Rosenbrock, Adam, Yogi and Adagrad reach the minimum).
* `Tycho.Race`: `:adamw` walked exactly as `:adam`, since Polaris's weight decay is 0 by
  default: it now has a decay of 0.01, as in PyTorch. `:adabelief` also walks as `:adam`
  in Polaris 0.2.0 (its second moment is the gradient's own): the docs say so.
* `Tycho.Race.run/3` and `Tycho.Kino.Race.new/3`: `steps: 0` gave a race of one point
  called stuck and negative steps crashed with a `MatchError`; a tolerance of 0 or below
  never reached anything; a learning rate of 0 or below, no optimizers, a start off the
  map or not a pair, and a spec that is not a rate or `{fun, opts}` gave a wrong race or
  an unclear crash. They now raise when the race is made, the widget's too. In
  `Tycho.Race.function/2`, minima or a start that are not points, and a function of the
  wrong arity, raise a clear error; `Tycho.Race.surface/2` checks its resolution.
* `Tycho.Kino.Race`: two optimizers of the same name shared their learning-rate slider:
  moving one set both. Each slider now moves its own.
* `Tycho.Genetic`: a dense layer made with `use_bias: false` was given a bias anyway:
  `size/1` counted 4 genes too many for a 2-4-1 network, `to_params/2` made a bias the
  model does not have and `predict/3` differed from Axon by up to 2.25. It now has none,
  in `Tycho.Topology` and `Tycho.Architecture.from_topology/1` too.
* `Tycho.Genetic.generation/3`: a fitness of NaN or an infinity crashed with an
  `ArithmeticError`, an empty population with an Nx error, a generation that is not an
  integer with a `FunctionClauseError`; unknown options were ignored, and a `:best` that
  does not fit the network raised after the generation's first events were out. They now
  raise a clear error before any event. `predict/3` takes lists, and says which shape it
  wants for the population and `x`.
* `Tycho.Genetic.generation/3` emits a `:start` event when an evolution starts, or starts
  again (its numbering goes back): run again, a cell's evolution was added after the
  last one, in `Tycho.Kino.Generations` and in the decision map's and graph's history.
  The terminal marks it with a line, as it does a training. `Tycho.Kino.Generations` now
  follows one evolution: another at the same time is left out, and the panel says so.
* `Tycho.Kino.Generations`: on a narrow screen the chart was cut (at 380 pixels, after
  half of the generations) and the histogram hidden: they now fit, the histogram below.

* `flight:` (`Tycho.Axon.attach/2` and `run.start()` in Python): a step was a spike when
  its loss was 4 times the median of the steps before. The losses of a classifier's
  batches are skewed (one with a hard example costs several times the median one), so on
  MNIST and on a two-class toy one step in 8 to 20 was called a spike, and the batches
  kept and the findings were those. A spike must now also be above the median by 4 times
  the usual change from one step to the next (`factor` times their 80th percentile): one
  step in 60 to 300 there, while planted wrong targets are still found each time their
  batch comes round. A `window:` below 20 never found a spike and now raises; `keep: 0`
  (find spikes, keep none) is accepted, as in Python. A loop of its own, whose state
  has no `model_state`, crashed the training at its first spike: the spike now says that
  there are no weights to take it apart from.
* `Tycho.Flight.explain/4`: a spike carried by 3 to a quarter of a large batch's
  examples (3 of 128) was said to point at the step as a whole; it now names the
  examples that carry it, as for 1 or 2.
* `Tycho.Kino.Flight`: the tabs of the spikes ran in one row past the widget, so from
  about the eighth spike on they were out of sight: they wrap.
* Docs: `Tycho.Flight` says how far off the loss of a step read from Axon's running mean
  can be (about `1e-7 × step × mean`, in 32-bit floats).

* `Tycho.Sharpness`: the reach interpolated the loss in a straight line between two
  radii, where it grows as a power of the radius: it came out about 6% short (up to 10%)
  of the radius where the median loss rises by `:rise`; it is now within 0.4% (up to
  3%), and the chart's curves bend the same way, so the reach marker sits on its curve.
  `directions: 0` measured two directions, and a radius of 0, an empty or unsorted
  list, or a `:rise` of 0 or below gave no error or a wrong reach: options that make no
  sense now raise before any work. Weights with no tensor of two or more axes gave a
  flat profile and no reach, as if the minimum were flat: they now raise.
* `Tycho.Kino.Sharpness`: a run whose epochs carried no weights was measured from its
  starting weights, as if they were its last; two trainings with the same name at once
  measured each other's weights (the second is now left out, and the widget says so);
  a run that ended in NaN showed "beyond the largest radius" (now it says the loss is
  not a number); `runs: "a"` raised an unclear protocol error. Options are checked when
  the widget is made, errors come without the stack trace, epochs count from 1, and the
  loss axis labels each power of ten with its own digits (0.001, not 0.0010).
* `Tycho.Landscape` and `Tycho.Sharpness`: weights without a layer of the model name it,
  where without EXLA the error printed every weight.
* `Tycho.Kino.Landscape`: `runs:` matches run names given as atoms or strings alike.
* Docs: `Tycho.Kino.Sharpness` and `Tycho.Kino.Landscape` evaluate the model, so from
  another node they need every layer's weights (`params: true`); the guide and
  `Tycho.Remote` listed the first as needing none and the second as needing only the
  layers it draws.

* `Tycho.Landscape`: with `:binary_cross_entropy` or `:categorical_cross_entropy` after a
  final sigmoid or softmax, the surface was computed from Axon's clipped probabilities, so
  where the model was confidently wrong the loss was capped (at about 16 for the binary
  one) and the surface flattened, up to 5% off the training loss at the corners of a plane:
  it is computed from the scores before the activation, as in training. Weights that moved
  along a straight line gave a plane with no second direction, which put every epoch at the
  origin: the second direction is then a random one across the line, and a side of the
  grid is never narrower than a fifth of the other. Options that made no sense (resolution
  0 or 1, a negative margin or span, a loss Axon does not have, an `:evaluate` of two
  arguments, `x` and `y` of different lengths) failed with an arithmetic error or a bare
  clause error, or drew an empty grid: they raise a clear error before any work. A loss
  that is not a number is named, and so are weights with nothing to move.
* `Tycho.Kino.Landscape`: a training resumed from an epoch erased the path it went on
  from: the path continues. Two trainings with the same `run:` at the same time mixed
  their epochs into one path: the second is left out, and the widget says so. Epochs
  that arrived while the surface was computed were not drawn until the next one, or
  never: they are. `runs: "a"` (a string, not a list) detached the widget from training at
  the first event: `runs:` must be a list (`run:` keeps one run). Options are checked when
  the widget is made, not when the first run ends. Epochs count from 1, as Axon prints
  them.

* `Tycho.Kino.Samples`: outputs and expected values that were tensors were never right, so a
  model that answered in tensors scored 0 at every epoch: they are compared by their numbers,
  and `2` against `"2"`, wrong although both read 2, is shown as Elixir writes them. Images
  were stretched to the lowest and highest value of each epoch, so an untrained
  autoencoder's flat grey was drawn as black and white noise and no two epochs compared:
  values between 0 and 1, -1 and 1, or 0 and 255 are drawn on that one scale, and the widget
  says which scale it uses. Epochs skipped while the function ran went unsaid: the widget
  says how many, how long the function takes, and how long it has been running. Two
  trainings at once were mixed, and one resumed from a checkpoint erased the epochs before
  it and called its first samples the start: it follows one, says which it leaves out, keeps
  the epochs until the checkpoint and names the epoch it goes on from. With no weights in
  the events it waited forever: it says why. A function that threw or exited showed an
  internal stack: it says what was thrown. `every:` of 0 or 1.5 stopped the widget without
  a word, and `every:` or `keep:` below 1 and a wrong `image:` were taken: they raise. In
  the timeline, an epoch of another kind says what it was instead of a blank. Epochs count
  from 1.

* `Tycho.Kino.Attention`: in cross-attention, `tokens:` cut the keys too, to the number of
  queries: a map of 5 queries over 9 keys was drawn 5 by 5, without a word. The keys are cut
  only when they are the queries' positions, and `keys:` takes a list per row. Two trainings
  at once were mixed in one slider, one resumed from a checkpoint erased the epochs before
  it, with no weights in the events it waited forever, and weights of another model of the
  same layers were drawn: it follows one, keeps the epochs until the checkpoint, and says
  why it has nothing. NaN weights were drawn as a map with a largest weight of 1: they raise,
  or, live, the error names the epoch. The note said that every row adds up to 1 also for
  scores before the softmax and for negative weights: it says what the rows add up to, and
  that negative weights are drawn as 0. More tokens than positions, more keys than keys, a
  label that is not text, token lists beyond the rows of `x` and `keep:` of 0 were ignored or
  raised obscure errors, some at the first click: they raise when the widget is made. It
  keeps at least 3 epochs of weights for the slider, no longer 20. Epochs count from 1.
* `Tycho.Attention`: maps of layers by name were taken in the order of their text,
  `layer_10` before `layer_2`: they are taken by number. A negative `example:` took the last
  row and one beyond the batch of a 5-axis tensor took the last one too, `length:` of 0 or
  less cut nothing or the wrong rows, and layers of different shapes raised an error of Nx:
  they raise and say what is wrong.

* `Tycho.Kino.Attribution`: two trainings at once were mixed in one slider, and one resumed
  from a checkpoint erased the epochs before it: it follows one, says which it leaves out, and
  keeps the epochs until the checkpoint. With no weights in the events it waited forever, and
  weights of another model of the same layers were explained without a word: it says why it
  has nothing. An error names the epoch, and the bars of the example before it go. A row of
  `x` with a NaN made `:mean` NaN for every example: the mean leaves it out. Labels beyond
  the outputs, a wrong number of class names, a baseline of another shape and options that
  are not positive integers raise when the widget is made, and not at the first click. It
  keeps at least 3 epochs of weights for the slider, no longer 20. Epochs count from 1.
* `Tycho.Attribution`: a class the model does not have gave attributions of 0, and `steps:` of
  0 or a baseline of another shape raised errors of Nx: they say what is wrong. A NaN asked
  whether the training had diverged or `x` had one: it says which, and an example with an
  infinity no longer raises an obscure error.
* `Tycho.Kino.Conv`: kernels of `channels: :first` convolutions (`{out, in, h, w}`) were read
  as channels last, without a word: wrong filters, and maps of the wrong shape. Both layouts
  are read, and the maps of the same network written either way are the same. *change since
  start* was computed in the browser from the pictures of the weights, rounded to 255 steps:
  with a small learning rate (1e-5) the sign was wrong in over a third of the cells, and the
  size of the change of a filter was off by up to 763%. It is computed from the weights,
  and the size of the weights and of the change counts all of a filter, also the channels
  not drawn. In grouped and depthwise convolutions the larger view numbers each filter's own
  input channels. It follows one training at a time, says which it leaves out, and one that
  goes on from a checkpoint keeps the epochs before it. With no weights in the events,
  weights of another model, a 1D or 3D convolution, or dense weights where the convolution
  is, it was empty forever or raised an obscure error: it says why. A NaN in a picked
  example, or in the layers after the convolutions, blamed the training and left the maps
  computing forever: it says which row, or from which epoch the prediction is not numbers,
  and the maps still show. Labels beyond the outputs, too few class names, `classes:` that
  is not a list and options that are not positive integers raise when the widget is made,
  and not at the first epoch. It keeps at least 3 epochs of weights for the slider, no
  longer 20, so large networks fit in memory. Epochs count from 1.
* `Tycho.Image`: a shape it cannot read as images suggested `image: {h, w}` also where only
  `image: false` works (2 channels): it says both.
* `Tycho.Manifold`: t-SNE and UMAP lost the neighbors of values far from zero, or in groups
  far from each other, to the rounding of f32: with values around 2000 and 100,000 (years and
  prices), 4% of the true neighbors were left, and with groups 100 apart and 0.01 wide, 19%.
  They are found in double precision, and all of them are there. UMAP added up the pulls of
  all the edges of a point in one step and went past: its layouts kept fewer neighbors than
  those of the published algorithm, and now are close to it (on 200 rows of 10 numbers, 0.73
  before, 0.85 now and 0.88 there). It counts a point as the first of its neighbors and gives
  copies of a point the weight 1, as published, and fits the curve of `min_dist:` more
  closely. One or two samples give a layout and not an error. Options that make no sense
  raise.
* `Tycho.Kino.Embeddings`: a NaN in one row erased every layer, and the widget asked whether
  the training had diverged: rows with a NaN or an infinite, in `x` or `y`, are left out and
  counted. When one layer is no longer numbers the others go on, and it says which and from
  which epoch. Two trainings at once were mixed in one history: it follows one, and says
  which it leaves out; a training resumed from a checkpoint keeps the epochs it had until
  there. Weights that are not those of the model were drawn without a word, and none at all
  gave an obscure error: it says why there is nothing to draw. With labels -1 and 1 both
  classes had the second name. `classes:` with more or fewer names than one-hot `y` has
  columns, with a name missing for a label, or for a `y` that is not of classes, raises. 499
  of 500 right is `>99%` and no longer 100%. It says when it draws a part of the rows
  (`samples:`), what the colors of a continuous target go from and to, and, in 3D, that the
  eight colors come back after the eighth class. Epochs count from 1.
* The accuracy of a straight cut on a layer of more than 100,000 units took half a minute the
  first time, and takes under a second. Very small values count as any others, there and in
  the projection, which is exact for layers of up to 16 units.
* `Tycho.Kino.Decision`: where the network gives NaN, the map was black, and the samples
  counted as of class 0 (a training that diverged read "accuracy 50.0%"): it is gray, it says
  so, and they count as neither right nor wrong. One NaN among the inputs took every sample
  off the map: that row is left out, and counted. Two trainings at once were mixed in one
  history: it follows one, and says which it leaves out; a training resumed from a
  checkpoint keeps the epochs it had until there. Weights that are not those of the model, or
  none at all, left it waiting with no reason: it says why. A log-sigmoid output was cut at 0,
  which it never passes, and not at a half. Past eight classes two had one color: the samples
  of the ninth on are rings. It says when it draws a part of the rows (`samples:`), and with
  hundreds of inputs a map takes milliseconds and not a second. Names with `<` or `&` are
  shown as written. `classes:` and `features:` with more or fewer names than the model has,
  labels it has no class for, one-hot `y` of another number of classes, `axes:` that is not a
  pair and a `resolution:` that is not from 20 to 200 raise. Epochs count from 1.
* `Tycho.Kino.Boundary`: one-hot `y` gave the points the classes of other points, silently:
  it is read as everywhere else. Weights of another shape (several outputs, a network of more
  layers) or none at all ended the widget with an error in the log, weights at 0 drew a line
  that was not there, NaN kept the last line, and a layer without a bias drew nothing: it
  draws the last one, and under the chart says why there is no line in the others. It follows
  one training at a time, starts over with it, shows the epoch, and says when another widget
  took its place. Labels of more than two classes, or between them, raise, as does `x` without
  two columns. It draws 5000 rows at most, and says so.
* `Tycho.Kino.Confusion`: one row for which the model gives NaN (a NaN among its inputs) left
  no matrix at all, and the widget asked whether the training had diverged: that row is left
  out, and counted. Two trainings at once took turns in the same matrix: it follows one, and
  says which it leaves out; a training resumed from a checkpoint keeps the epochs it had until
  there, and one that starts again no longer shows the matrix of the last one until its first
  epoch. A training that sends no weights left it waiting: it says why. One error in 332 read
  "0%", and 1999 of 2000 right "100.0%": they are `<1%` and `>99.9%`. Of many classes, all the
  probabilities of every example went to the page (with 100 classes, 35 MB for 30 epochs, and
  up to 500 epochs kept): now the highest three and that of the label (11 MB for 120). It says
  when it is over a part of the rows (`samples:`). `classes:` or `features:` with more or
  fewer names than the model has named the wrong ones: they raise, as does one-hot `y` for
  another number of classes, and an `image:` that is no size; one name per feature of a
  series names each of its steps. Epochs count from 1.
* `Tycho.Kino.Graph`: the neurons ran some networks with another function than Axon's: the
  options of an activation were lost (`Axon.leaky_relu(x, alpha: 0.3)` drew with 0.01),
  and `hard_sigmoid` and `hard_silu` were wrong, so that the output shown, and the answer
  called right or wrong, could be another network's. They now match `Axon.predict`, here and
  in `Tycho.Kino.Decision` and `Tycho.Genetic`. A softmax
  over the samples (`axis: 0`) is no longer taken for one over the classes.
  In the map, two branches made in another order than they are joined had each other's
  parameters; a layer used twice was counted twice in the total; `Axon.block` showed no
  parameters; a model of more than about 127 layers raised; and an input without a shape gave
  0 parameters everywhere, without a word: it says what to give. A closed group left its
  layers at zero out of its color, and showed the mean of the others: it is now the number of
  all its weights together. A layer that did not move is gray, one that became NaN red (both
  looked as if there was no data), and the running averages of a batch normalization, which
  follow the data, are no longer counted as weights. The smallest, largest, mean and
  deviation of the weights of a large layer came from a sample of them, up to 7% off, and are
  of all of them. The update is relative to the weights of the epoch shown, as in the
  gradient flow.
  Labels that are numbers were read as classes: they are targets, shown beside the output.
  With one output, `classes: ["no", "yes"]` names both. Past 1000 `inputs:`, the first 1000
  were taken (of sorted data, one class): they are spread over all. A network with one input
  raised. Two trainings at once were mixed: it follows one, and says which it leaves out; a
  training resumed from a checkpoint keeps the epochs it had until there. Weights that are
  not those of the model, or none at all, left it waiting with no reason: it says why. A
  network of 1.5 million weights sent 273 MB to the page, and sends 41: it keeps fewer epochs
  of a large one. Epochs count from 1, and the options are checked when the widget is made.
* `Tycho.Embeddings`: in a model whose branches are made in another order than they are
  joined, a layer's activations could be computed with the weights of another, or raise.
* `Tycho.Kino.Compare`: past `window:` points in a chart (5000 by default, for all the
  runs together), the first run lost its start, silently (of three runs of 1920 steps, the
  first kept steps 1181 to 1920). The runs with more than their share now keep every other
  point, their first and last included, and short runs keep all of theirs. A run took the
  color of its place among the runs of each chart, so that one with no accuracy changed the
  colors of the accuracy chart, and past ten runs the colors came round again: a run keeps
  its color in every chart, twenty of them. The vertical axis started at 0 (a loss going
  from 0.87 to 0.84 was a flat line) and no longer does; the legend's colors, drawn at the
  opacity of the faint raw curve, could hardly be told apart; a click on a run in the
  legend now picks it out of the others. In the table, a validation value that became NaN
  showed `-` and a training one `nan`: both are `NaN`. The runs are listed in the order they
  came (run 10 came after run 1), and the hyperparameters to six digits (0.009, not
  0.009000000000000001). `metrics: ["validation_loss"]` looked for `validation_validation_loss`
  and drew empty charts; `metrics: "loss"` raised a protocol error, and `smoothing:` that
  is not a number was taken as 0.99: they raise with what to give, as do a `window:` and
  `runs:` that are not what they should be.
* `Tycho.Kino.Histograms`: the histograms are drawn from 1,024 values of each layer, taken
  at a fixed step, which fell on the same units: of a layer of 16, the activations were
  those of units 0 and 8, and of one of 32 the gradients were those of the even ones. They
  are now spread over all the units, as are the 100,000 values that the percentiles of a
  larger layer come from; the mean, the deviation, the norms and the counts of dead and
  saturated units were right and are the same. The values were rounded to five decimals,
  so that gradients below 1.0e-5 were all 0: they keep five significant digits. A layer
  with NaN outputs said "dead 0/16", and says NaN. `inputs:` with a model that is not a
  chain of dense layers, or with layers summarized together, showed no activations and no
  reason: a line under the panels gives it. Weights that do not fit the model left the
  widget empty, and now only the activations are missing. The options are checked when the
  widget is made. Epochs count from 1, and a training resumed from a checkpoint keeps the
  epochs it had until there.
* `Tycho.Kino.GradientFlow`: in a report and in the table of runs the layers were in the
  order of their names, under a text that reads them from the input side: an LSTM before two
  dense layers was drawn last. The order now comes from the recorded model, there and in the
  histograms, which also take it from a model with branches; where nothing gives it, a line
  says that the rows are by name. The colors went from the smallest
  value to the largest, so that the layers of a healthy network, a few times apart, looked
  like a gradient that fades: they cover a factor of 10,000 at the least. A gradient of
  exactly zero had the color of the smallest one, and is gray. Only a norm below 1.0e-7 was
  marked as vanishing: it is now what `Tycho.Health` counts (or over 10,000 times below the
  layer that gets the most), here and in the histograms, named in a line under the map, and
  not the layers frozen on purpose. Past about 800 epochs the map was wider than the page,
  its last epochs and its scale out of sight: it fits. Two trainings at once were mixed, each
  epoch compared with the weights of the other: it follows one, and says which it leaves out;
  a training resumed from a checkpoint keeps the epochs it had until there. A training with
  no weights or gradients to draw said "Waiting for the first epoch…" to its end, and an epoch
  that could not be drawn lost its message when the page was opened again: both say why. Epochs
  count from 1, and `group:` and the model are checked when the widget is made.
* `Tycho.Kino.Curves` and `Tycho.Kino.Histograms`: two trainings at once were mixed: two
  charts per metric with their curves zigzagging between them, and the weights of one
  compared with those of the other. They follow one training at a time: one that starts
  while another trains is left out, and a line under the widget says so. A training cut
  short (a cell stopped, a crash) does not keep the next one out.
* `Tycho.Kino.Curves`: the epochs counted from 0 ("best: epoch 19" for the last of 20) and
  count from 1, as the terminal and the progress panel write them. The step chart drew
  every metric on one scale (a learning rate was a flat line at 0 beside a loss of 2):
  each now has its own row and scale, and a NaN step is no point instead of a broken one.
* A direction declared for the validation value (`modes: %{"validation_moves" => :min}`)
  now holds for the training one too, as the other way round already did.
* `Tycho.Terminal`: a run resumed from a checkpoint counted its epochs from 0 against
  the whole: at epoch 5 of 10 it said 1.5 s left when 0.8 s were, and at the last
  epoch still 0.7 s; the time left is now of the epochs ahead, and its progress bar,
  which had no fraction in a resumed run, has one from its first epoch's end. Epochs
  counted from 1 in the lines and from 0 in the best ("epoch 8/8", then "best val_loss
  (epoch 7)") and in the problems found ("step 4 (epoch 0)" beside "epoch 1/4"); they
  count from 1 everywhere. A loss that became NaN was written "nan" with no word of it
  at the end: it is "NaN" (and "∞"), and the last line says what was lost and from
  which epoch. Two runs at once printed lines no one could tell apart: each line then
  starts with its run's name. On a terminal narrower than the bar, the bar wrapped and
  left one of its rows behind at every redraw (also with `device: :stdio`, whose width
  was not read): what does not fit is left out. A recording followed with
  `Tycho.Remote.tail/2` printed the times of the reading ("-1474 ms", "halted in 7 ms"
  for 10 s of training): they are the training's. A learning rate from a schedule was
  written as 7.290000000000001e-5 and is 7.29e-5. `metrics: "loss"` raised a protocol
  error, and `progress:`, `color:` or `health:` that are not booleans, or a `device:`
  that does not exist or has ended, were taken and ended the terminal at its first line,
  with a crash report: they raise with what to give. A device that goes away while it
  trains now stops the terminal with one warning, and `stop/1` of one that has ended
  returns `:ok`.
* `Tycho.Report`: the report of a training whose loss became NaN said `completed` at the
  top, with no table of metrics and no curve, and no word of NaN before the diagnosis
  further down; it now says "NaN at epoch 3" beside the status, gives the last value
  and when it was lost in the table, and above the curve. A run resumed from a checkpoint
  or a branch said "5 of 8 epochs" when it trained to the end: it says "epochs 3 to 7"
  (the runs table no longer adds "/8" to those either). The network panel
  (`Tycho.Kino.Graph`) kept at least 20 epochs of every weight: the report of a network
  of 270,000 weights was 52 MB, and one of 3,000 epochs took two minutes. The report now
  draws the network at as many epochs as fit in about half a million weights (the last
  one always): 4 MB and 7 MB, the second written in 18 seconds. In a notebook, the panel
  turned every weight into lists in the training's own process at each epoch; it now
  does it in its own process, behind a relay that skips epochs when it is behind, as the
  other panels of weights do, rounding them five times faster. `smoothing:` and `max_points:` that
  are not numbers were taken (as 0.99, or as no limit), `max_points: 0` and a run that is
  not one failed deep inside, and a folder for the recording or for the report raised
  `File.Error`; they all raise with what to give.
* Python: in a distributed training (`torchrun`, Lightning or the Hugging Face Trainer on
  several processes), each process read Pause, Stop and the learning rate on its own, a few
  steps apart: a Stop ended one process while the others waited for it forever (with two or
  four processes: 6 of 6 hand-written trainings hung, 2 of 2 with Lightning, 1 of 2 with the
  Hugging Face Trainer), and a new learning rate, taken at different steps, left the
  processes' weights apart, silently. The first process now reads the requests and shares
  them through `torch.distributed`'s store, and every process applies each at the same step.
  A loss that is not one number (a loss of each example) was dropped without a word and is
  refused, as are a run without a name, `every`, `epochs` and `steps_per_epoch` that are not
  positive integers, an optimizer without `param_groups`, a label that is not a class index,
  a learning rate of 0 or less in `what_if`, and a folder as `path`; events given after
  `done()` went on to Elixir through Pythonx and now go nowhere, with a warning. The metrics
  given to `run.step` besides the loss went out as their last step's value; they are
  averaged as the loss is. The recording's backend named the devices the machine had ("torch
  (mps)" for a training on the CPU); it is now where the optimizer's weights are.
  `Tycho.Python.listen/1` checks `path:`, and `stop/1` of a listener that has ended is
  `:ok`.
* `Tycho.Remote`: a recording deleted and written again at the same path, already longer
  than what had been read when it was read next, was read from the middle of a frame:
  nothing came any more, silently, and `status/1` still said connected; the follower now
  sees that the file was replaced and reads it from its start. A Pause or Stop pressed
  while the node could not be reached was lost, silently (the training went on to its
  end); it now waits, is sent when the node is back, and the log says so. A request that
  cannot be written next to a recording is logged instead of ending the follower.
  `follow/2` of this node sent every event twice and is refused; `tail/2` of a folder, of a
  file that is not a recording or of a wildcard followed nothing forever, and `poll:` that
  is not a positive integer ended the follower at its first read; odd `run:`, `as:`,
  `cookie:` and `recording:` failed deep inside or were taken; they all raise with what
  to give. `status/1` of a follower that has ended is `nil`.
* Runs: a run whose metric became NaN or infinite listed as `completed` with no value,
  the same as a metric never measured; `Tycho.Run` now has `:diverged` (the first epoch
  each metric stopped being a number, and what it was), the history marks those epochs
  with `:lost`, and the runs table shows the value in red and "NaN at epoch 3" beside the
  status. The summary of a long run (thousands of epochs of several metrics) is larger
  than the events a listing leaves unread, and was left unread as well, so the listing read
  every event of the file instead (a 426 MB recording: 2.5 s, now 0.18 s); it is now read.
  A file in a folder that is not a recording, or cannot be read, stopped the listing of
  the whole folder (or was listed as nothing, silently); it is now left out and logged.
  `Tycho.record/2` with an option of the wrong kind (`params: "no"`, `until: :foo`,
  `hyperparams: 3`, `data: 3`, a folder as the path...) recorded anyway or failed inside the
  recorder; it now raises with what to give. `Tycho.replay/2` with `speed: 0` or a negative
  one failed with a `FunctionClauseError`, `only:` with a name not in the recording replayed
  nothing, silently, and odd filters of `Tycho.Runs.list/2` or values of
  `Tycho.Runs.annotate/2` (an artifact that is not `{kind, path}`, a run whose file is gone)
  failed deep inside or did nothing; they all raise with what to give, and `only:` names
  the runs the recording has. `status: "completed"` lists as `status: :completed`.
* The Python package is on PyPI: `pip install tycho-ml` (it is imported as `tycho`).
* `Tycho.Fork`: a branch whose learning rate changes from a constant to a schedule, or the
  other way, started Adam's moments over and its schedule from step 0; it now keeps the
  moments and the schedule goes on from the step the training is at, as a training whose
  rate changed at that step (the same to the last bit). `Tycho.Fork.keep/2` with a name it
  does not have stopped every branch and the base; it now raises, as `stop/2` does.
  `keep: [by: name]` with a metric the epochs do not have kept one at random and only said
  which way it took the metric; it now stops none and says so. A fork asked of a training
  that had ended made `await/2` wait forever, and one asked `at:` an epoch the training did
  not reach never started, silently; the first now raises and the second is logged. The
  same change asked twice made two runs of the same name, whose epochs mixed in one
  history (and a `name:` of the base mixed into the base's); it is now numbered, `(2)`, and
  a `name:` taken is refused. `fork/3` with an unknown `from:` returned `{:error, message}`
  and now raises, a bare keyword list of variants and `keep:` that is not a keyword list
  raise with what to give, and a branch with no change is named `"base › no change"`.
* `checkpoint: [best: name]` with a metric the epochs do not have (a typo) kept no checkpoint
  and said nothing; it now says so once in the log, with the metrics they have.
  `checkpoint: [best: 3]` failed with a `CaseClauseError` and `[best: false]` alone kept
  nothing; both raise with what to give. `Tycho.Checkpoint.resume/2` and `model_state/1`
  given something other than a checkpoint (`nil`, an entry of `list/2`) raise with what to
  give instead of a `FunctionClauseError`. A file that is not a recording says so.
* `Tycho.Checkpoint`: the docs say what was measured (a resumed training is the same to the
  last bit when the data comes in the same order; `epochs: n` is `n` more epochs; NaN is
  never the best; a full disk or a cut file keeps the checkpoints before).
* `Tycho.Axon.model_state/1`: the weights from what `Axon.Loop.run/4` returned for a
  trainer. Axon 0.9 returns the loop's state, which `Axon.predict/4` does not take, where
  Axon 0.8 returned the weights; the examples that predicted after training (the
  calibration, slices, regression and threshold guides and docs) broke on Axon 0.9 and now
  take the weights with it.
* `Tycho.Axon.attach/2`: the step of an epoch event (and of a checkpoint or a change) was
  that of the last step event, up to `every - 1` steps behind (with `every: 100` and 6 steps
  per epoch, every epoch said step 0); it is now the step the epoch ends on. A training
  resumed with Axon's own `Axon.Loop.from_state/2` counted the steps it had already done
  twice (200 steps, then the resumed run said 500); it now goes on from 200, as
  `Tycho.Checkpoint.resume/2` did.
* `Tycho.Axon.attach/2` checks its options when it is called: `every:` 0, negative, a float
  or `nil` broke the training with an `ArithmeticError` (or, negative, sent every step);
  `params:` and `timing:` that are not booleans, a `loss:` Axon.Losses does not have, a
  `metrics:` name Axon.Metrics does not have or `metrics:` without `validation:`, a
  `validation:` or `gradients:` whose `x` and `y` differ in rows, and `hyperparams:` or
  `model:` of the wrong kind were taken silently or failed at the end of the first epoch,
  some with an unrelated error. Attaching twice to the same loop sent every event twice; it
  now raises. Validation rows the model cannot take (another width, labels of another
  shape) fail as the training starts instead of after its first epoch.
* `Tycho.Report`: the panels of weights and gradients were asked what they show before
  every epoch had reached them, so a report showed some epochs, not the same ones from one
  writing to the next (of 6 epochs, 1 to 4). They now show every epoch, or 60 evenly spread
  of a longer run, first and last included, the same every time, in the time it took.
* `Tycho.Loop`: a list of metrics that are not pairs (`[1.0]`) was a training without
  metrics, and two metrics of the same name (`:loss` and `"loss"`) one of them; both now
  raise. `hyperparams:` that are not settings named with atoms (`%{"lr" => 0.1}`, which a
  branch could never change, `3`, `[1, 2]`), an empty `run:`, `step/2` given a number for
  its metrics, and `step/2` or `key/1` given something other than the run failed with
  unrelated errors or not at all; they now say what is expected. Its documentation says
  what its events do not carry (timings, gradients, the validation by parts).
* `Tycho.Kino.Performance` said a training without timings had been given
  `timing: false`; it now says only `Tycho.Axon.attach/2` measures them.
* `Tycho.Kino.Progress` follows one training at a time: the run named in `run:`, or else
  the latest that started. With two at once it mixed them (the epoch of one with the total
  of the other, 6 of 8 for a run of 12) and, after a Stop, showed the other as stopped while
  it went on training, with its buttons off.
* `Tycho.Kino.Progress`: a genetic algorithm's generation and the weights of its best, an
  epoch of the same number, counted as two epochs, and the time left was 0.4 of the time
  that was left; it is now within 1.0 to 1.2. An epoch event without a number or with one
  in text, a pause or a generation in text, or a change that is not a name stopped the
  panel; a total in text broke it later. `total:` is checked. Past a total that was wrong,
  the time left is not shown, where it said 0.
* `Tycho.Terminal`: the time left is the one of `Tycho.Kino.Progress`. It averaged the
  first epoch, with the compilation, into all of them: with Axon on EXLA, 6 to 66 times the
  time that was left, on every line. A generation with the weights of its best is one line,
  where it was two.
* `Tycho.replay/2`, played back at once (the default): each event says when it was
  recorded, so `Tycho.Kino.Progress` shows the training's time (it said 2 ms of a 1.4 s
  training).
* `Tycho.Control.request/2` with an action other than `:pause`, `:resume` or `:stop` raises
  a clear error; a run named `5` is the run `"5"`, as for the listeners.
* A training that becomes NaN, on a page already open: `Tycho.Kino.Calibration`,
  `Slices`, `Regression` and `Examples` said why they had stopped, and lost the message
  when a good epoch held back a moment was drawn after it; a page opened later still had
  it. The message now stays until an epoch can be measured. `Examples` also says all the
  epochs it leaves out ("Epochs 3 to 7 are left out"), where it named the last.
* `Tycho.Kino.Slices` said "No slice found" of an epoch whose errors are NaN,
  `Regression` "No errors yet", and `Sharpness` "waiting for a run to end" beside its
  own error: they now say that there is nothing to measure.
* `Tycho.Health`: with NaN outputs, whose largest is always the first class, it warned that
  the answers were worse than the most common class. With a loss that is NaN over weights
  that are still numbers (one bad batch whose update was left out, after which the loss of
  Axon is NaN until the training ends), it said the weights were NaN too: it now says that
  the training goes on. It no longer says that the training loss is a number once it is not.
* `Tycho.Landscape`: with weights of a training that diverges, near 1e18, or very small
  ones, near 1e-25, the plane said it captured 0% of the movement: the squares did not fit
  in a float.
* Numbers of a training that blew up are written as 7.62e17 and not with all their digits,
  in `Tycho.Kino.Histograms`, `Conv`, `Attribution` and `Sharpness`, and on the axes (it
  was "7.5e+24B"); a rise of 100 times or more is said in times, and not in percent
  ("+70424737566262771634641397874688%").
* `Tycho.Kino.Progress` said "running", with a **Pause** button, of a run paused or stopped
  from elsewhere: another panel, `Tycho.Control.request/2` or an action of
  `Tycho.Diagnosis`. It now says so within half a second. On an open page the elapsed time
  stood still during a pause and then jumped: it goes on, and what is left waits. The
  steps per second no longer count the pause as a step (one of 3 s took 30% off them).
* `Tycho.Kino.Health`: after a training stopped in the middle of an epoch, the open page
  stayed on an earlier count of events than the one it had when opened again.
* A training stopped before the end of its first epoch: `Tycho.Kino.Sharpness` measured the
  weights it started from as those it ended in, and `Tycho.Kino.Landscape` said it was
  waiting for training. Both now say that it ended before its first epoch did.

## 0.3.1 (2026-12-12)

Worth updating for what 0.3.0 says with confidence and is wrong: overfitting was said of 192 of
345 ordinary trainings, where in nearly a quarter of them thousands of other rows said the
network was no worse; in a search of ten trials, a hyperparameter that does nothing was given an
importance of 0.5 or more in nearly half of them; a diagnosis read from a recording had the
findings of earlier epochs; and a what-if whose branches went to NaN was "no effect at all".

Nothing new to use: every finding was measured on data with the problem and on data without
it, and those that were wrong too often were fixed. The details are below.

**Said something was wrong, and nothing was**

* **What mattered**, in `Tycho.Search`: with ten trials and four hyperparameters that do
  nothing, one of them had an importance of 0.5 or more in nearly half of the searches. The
  numbers stay; `beyond_chance` (in the result, and in gray in the widget for the others)
  names those chance would not explain: 4 searches in 100 name one that does nothing. On
  searches of 30 trials over real trainings, the learning rate is named in 56 to 98 in 100.

* **Losses below zero** (a log-likelihood, minus a similarity): `Tycho.Kino.Health` called
  them diverging, with a healthy training stopped by `halt_on:`, and `Tycho.LRFinder` stopped
  at zero, sometimes with a suggestion that came from that stop. Both now measure how far the
  loss has come.
* **A metric that is NaN** (a precision with nothing to divide by) was "the weights are
  garbage", critical. Only the loss is, now. Other metrics are the new `nan_metric`: a warning
  for the validation loss, which was silent, and a note for the rest.
* **Exploding gradients** of a target in the thousands, or of a deep network that starts to
  learn; **vanishing gradients** and **frozen layers** of layers frozen on purpose; **spikes**
  and a **noisy loss** in long healthy trainings with small batches.
* **Overfitting** when the validation loss rises by chance. In 345 ordinary trainings with 100 to
  1000 validation rows it was said of 192, and the first time it was, thousands of other rows
  said that the network was no worse in 23% of them. `Tycho.Axon.attach/2` now sends the
  validation loss of ten parts of the rows, and the rise has to show across them: 7%. What is
  left in doubt is a note, `validation_up`, which says to wait.
* **Diverging**, critical, from one batch with a wrong number in it: the reading after an enormous
  one now says whether the network came out of it. **The loss stopped improving** compared two
  epochs, and one a little higher was enough: it is now the lowest of the last five against the
  lowest until then, and a loss that goes up is told as that, with its own advice. **The loss
  bounces** was said of losses that fell from one epoch to the next: in 4% to 6% of ordinary
  trainings, and now in 2%.
* **The error was lower at an earlier epoch**, in `Tycho.Regression`, from a few examples far
  off: with a target trained as its log, in 480 trainings on public data read on 300 to 2000
  rows, 8 of the 50 times it was told the error was not lower there on the rows not seen. When
  chance could make the rise (under 2 standard errors of the squared error per example) it is a
  note that says so; the warnings held on the other rows in 58 of 58, in these trainings and in
  480 new ones.
* **The errors follow a feature**, **bend with the prediction** and the leans, in
  `Tycho.Regression`, where the error only grows with the value: chance was judged with one
  variance for all the parts, and the part where the error is largest strays the most. With
  perfect predictions of a target whose log has a standard deviation of 1.1, one of them was
  told in 31 of 300 sets of 60 examples and in 21 of 300 sets of 300; with three far-off
  examples in one corner of a feature, in 368 of 400 sets of 60. Each part's own variance is
  used now (the test of Brown and Forsythe): 10, 8 and none.
* **Errors that grew**, in `Tycho.Regression`, compared each example with its own lowest error,
  which was mostly a lucky one of the first epochs: in 680 trainings on public data whose RMSE
  ended within 2% of its best, a median of 11% of the examples were listed. They are compared
  now with the epochs where the RMSE was lowest: 0.1% in the same trainings, and 8% where the
  RMSE had risen by 10% or more since its best.
* **Dead ReLU neurons**, a warning, from a handful of `inputs:`, where half of a healthy layer is
  silent: under 20 rows it is a note that asks for more.
* **Since when**: an alert that went away and came back said it had been there since the first
  time.
* **Overconfident, underconfident or off in places** was said of nine in ten perfectly
  calibrated models with 300 examples, as with so few no ECE is near 0. `Tycho.Calibration`
  now takes chance into account (`chance`), says when there are too few examples to tell
  (`within_chance`), and suggests a temperature only when it is beyond chance too.
* **Confidence outgrew correctness** when the validation loss rose by chance, or from a handful of
  rows in a model that is right as often as it says. In 480 ordinary trainings, each measured
  on 100, 300, 1000 and 2000 rows, it was said 356 times: in 8% of them the loss had not gone up
  on thousands of other rows, and in 21% the confidence had not moved away from the accuracy. The
  rise has to show across ten parts of the rows now (`nll_parts`), with a temperature above 1:
  230 times, none where the loss had not gone up. What is left in doubt is a note, and a widget
  that skipped epochs says "from about epoch 8".
* **Temperature 0.02 would fix most of it**, of a model that was right every time, and **temperature
  50**, of one whose probabilities tell nothing. The first says nothing now, and the second
  that no temperature would help.
* **Test rows also in the training set**, critical, and duplicated rows, in tables with so few
  different values that equal rows are other people. `Tycho.Data` estimates how many chance
  makes (`by_chance`) and makes a note of them. When the training rows repeat by chance too, they
  are the measure (`expected`), and what goes beyond it is said: in nine real tables without a
  copy, split at random, in none of 108 splits, and with a tenth of the test rows copied in 105.
* **Values never seen in training** of an age, or of any count, by the few that chance leaves
  out: for a table of 300 people, in one random split out of three. It now takes off what the
  training rows with a value of their own explain.
* **Features that give the class away**, critical, from a handful of rows of a rare class: an AUC
  of 0.977 came out as 0.99 in nearly half of the samples with 14 frauds. It now counts its
  error. **Features that give the target away** is critical from a correlation of 0.975 on, a
  warning before ("almost give"), and takes 15 rows.
* **Pixels not scaled** was said of standardized images.
* **The same patient on both sides** of rows without one: NaN is nobody. And the label 5 of a
  tensor and the "5" of a file are now the same one.
* **Probably mislabeled**, now **Suspect labels**, was said of up to 27% of the examples where
  every label was right and the classes overlap (customers who leave, patients who get better),
  and where 3% of the labels were wrong, four in five of those it named were right. It now takes
  a label that in most epochs had less than 20%, and a margin below -2 on average (the label
  less than 14% as likely as the class preferred). In 270 trainings on 13 public datasets, new
  to it: 0.2% of the examples where every label was right, and of those it named with 3% or 10%
  of the labels changed on purpose, 97% to 99% were changed where the network is right 85% of
  the time or more, 44% to 53% where it is right less than 70% of the time. The docs said that
  it sees the wrong labels a network learns by heart: 32 of 5800 were named. `Tycho.Examples` has the table, and
  says that most wrong labels are not among the suspects.
* **Better than the baseline**: of ten equally good configurations, `Tycho.Seeds` called some
  better or worse about three times in ten. The intervals now hold for all of them
  together, and the verdict says so.
* **Better than the baseline, from a few resamples**: `Tycho.Seeds` drew its intervals from a
  bootstrap that, with few seeds and several configurations, read the far ends of the spread
  from a handful of resamples. Between equal configurations it called one better up to 24
  times in 100 (accuracies in steps, ten configurations, five seeds), and 11 to 15 with a
  skewed spread or one run in ten that stalls. Student's t, now: 0 to 7 from five seeds. On
  three recipes trained on six sets of public data, five seeds drawn from 200, its interval
  holds the truth 96 to 99 times in 100, where the bootstrap's held it 82 to 97, and it finds
  a real difference up to 17 times in 100 more often; less often only on frauds (1 or 2 times
  fewer, and 9 to 11 with 10 or 20 seeds by the error rate, about 11 errors in 11000). The
  same gain with every seed (accuracies on a few examples) made an interval of no width, and
  a winner from three seeds: how many seeds agree now decides. Two equal values whose means
  differed in the last bit made a winner "by 0".
* **Served worst by** named a group by chance in up to 70% of the cases with 60 small groups:
  it now takes into account how many there are, and when the worst one has too few examples to
  tell, says that.
* **A `y` with several columns that are not one-hot** (several labels a row, several numbers,
  an autoencoder) was read as one class per row, the column with the largest value: an
  autoencoder had "unbalanced classes", three numbers to predict had "only one class in
  training", and six good labels were "underconfident". Now `Tycho.Data` checks `x` and says
  that `y` was not checked, the slices measure one output and say which (`output:`),
  `Tycho.WhatIf.examples/6` takes the mean squared error of the row, and what needs a class,
  such as the calibration or the confusion matrix, raises and says how to give one label at a
  time. The same for the labels given to `run.examples` and the flight recorder in Python.
* **It holds back, it goes too far** was said of up to 37% of the best possible predictors
  (300 examples, a target with a long tail), as the larger errors of the larger predictions
  lean one way or the other by luck. Now 1% or less.
* **No better than always saying the average**, a warning, was said of up to 16% of the models
  with 60 examples that do explain a fifth of the variance. With too few examples to tell, it
  says that, in a note.
* **What mattered** in a search gave 0.87, of 1, to a hyperparameter that does nothing, with 5
  trials and five choices. It now takes off what chance would tell, and sees what is best in
  the middle of its range, as a learning rate is: 0.21 before, 0.85 now.
* **Target values far from the others** in every normal target with many rows: the limit goes
  up with the rows. **Drift** because of a single huge value in a small test set.
* **A winner from a few rows**, in `Tycho.Versus`: two frauds in 1000 transactions hold most of
  the difference between two models, and the mean is that of how many happened to be drawn.
  With two recipes trained on public data and 1000 transactions drawn anew each time from
  11000, "does better" went the wrong way in 318 of 3200 comparisons. When the spread of the
  differences rests on fewer than 5 rows (or groups) it is not said, and why is: 67, most of
  them with one fraud drawn or none, which no comparison of these rows could see. On five
  other sets of public data, it costs 0 to 4 in 100 of the differences found.

**Did not say it, and should have**

* `Tycho.WhatIf`: **a change that made branches diverge was "no effect at all"**. A fork
  kept only the numbers of its branches, so a branch whose loss became NaN vanished from
  the pairs without a word: a change that took 3 of 5 branches to NaN was said to leave
  the loss "exactly where the placebo had it", with the hint that the build function
  did not read it. The branches of a fork now say which metrics diverged (`diverged`),
  the result counts them (`:diverged`), and a change whose branches diverge where none
  without it does *made it worse*.
* `Tycho.WhatIf`: **"helped" from three pairs one example apart**. With a metric in
  steps (an accuracy on a few examples), the same difference in every pair gives an
  interval with no width, which was read as leaving 0: a change that did nothing was
  said to help, from 3 pairs that agree by chance one time in four. The verdict is now
  decided as `Tycho.Seeds` decides it, and the text says why it cannot tell.

* **A diagnosis read from a recording was behind**: the widgets that report findings
  (`Tycho.Kino.Slices`, `Tycho.Kino.Calibration`, `Tycho.Kino.Regression`) measure each
  epoch in their own process, a moment later, and those of the last epochs came after the
  end of the run, when the recording had stopped. In the census notebook, the file had the
  slices of epoch 12 of 14 and the calibration of epoch 13: it said "Well calibrated" where
  the final model was a little too sure when it said more than 50,000. With a tracker on the
  same rows too, each slice was listed twice, with the numbers of two epochs (4 warnings for
  2). A recording of a run that reported findings now waits for them, until none has come
  for 2 seconds (30 at most).

* **A slow handler of your own**, in `Tycho.Kino.Performance`: a handler of
  `:iteration_completed` added to the loop before `Tycho.Axon.attach/2` (Axon's log is one)
  was timed as part of the training step. With 5 ms of it after each step, the widget said
  the computation was the limit: 5.2 s of compute, against 0.85 s without it. Tycho's end of
  a step now comes before every other handler, and that time is between steps, as the docs
  said: 3.51 s measured for 3.52 s spent.

* **Several runs at once** (`Tycho.Fork`) in one widget without `run:`: each figure came
  from the run that reported last, without saying which, and a run's start wiped what the
  other had. The summary now has `run` (that of its figures) and `runs`, and the widget says
  that several runs train at once and to give it `run:`. With `timing: false`, it said
  "measuring…" to the end; it now says the events carry no timings.

* **A learning rate that diverges**, from `Tycho.LRFinder`: when the loss falls to nearly 0
  on most batches (a rare class), the test can end with its loss still at its lowest, and the
  suggestion was then a tenth of the last rates, in green. Over 24 trainings on public data,
  10 of the 11 such suggestions diverged when trained, all with `clear: true` (0.3.0 said
  that every bad rate came from a test without a clear fall). The result now has
  `lowest_at_end`, and the chart says the rate may diverge. Of the other tests, none
  suggested a rate that diverged; the guide gives how well they trained.

* **Validated every few epochs**, in `Tycho.Search`: without `metric:`, an epoch without a
  validation loss counted with its training loss, far lower. The best trial and what
  mattered followed the training loss: a hyperparameter that only moved it had an
  importance of 1.0, the one that decided the validation loss 0.5. Now the validation loss
  of the epochs that report it, in the widget too, and an epoch without it does not stop a
  trial under `prune: :median`.
* **A training that diverged** after a good start was the best trial of the search, with
  the value it had before. It now fails, saying when it diverged, keeps that value, is never
  the best and counts as the worst in what mattered.
* **A trial the search heard nothing from** (the run name not given to the training, or
  no epoch with the metric) ended `:completed` with no value, and the search with no best,
  without a word. It now fails, and says which of the two.

* **Validated every few epochs**: without `metric:`, `Tycho.Seeds` took each epoch's validation
  loss, or its training loss when it had none. The last epoch's result, or the best, could be
  a training loss, lower than any validation loss and the same for every configuration: a
  difference of 0.2 came out as "No difference". Now the validation loss of the epochs that
  report one, in `Tycho.Kino.Seeds` too. A metric that no epoch reported was called a training
  that diverged, with advice to lower the learning rate; it is now said.

* **A learning rate far too high**: the loss reached 10³² and all that was said was vanishing
  gradients, as it had blown up before the first reading. `Tycho.Axon.attach/2` sends the loss
  of the first batch, and `diverging` compares with it. And in a training that sends only its
  epochs, nothing was ever said of a loss that blew up.
* **A loss that is still where it started** after 6 epochs is a warning, with what to look at,
  and no longer "stopped improving". So is one that hardly moves, with a learning rate far too
  low: it passed in silence when the first batches had harder rows.
* **Too sure when it answers** one of the classes, **overconfident** and **underconfident** waited for
  more than they needed: chance was counted by a bound, and is now counted exactly. With 2000 rows,
  an answer whose confidence is 10 points or more off is told in 124 of 136 trainings, where it was 99.
  In 5,760 sets of answers that are right exactly as often as they say, something was called off in 44.
* **Probabilities rounded to two places**, which do not add up to 1, were taken for logits: an honest
  model was "underconfident", with 48% of confidence where it said 74%. So were those of a sigmoid per
  class. What is between 0 and 1 in every row is now a share of its row, in `Tycho.Calibration`,
  `Tycho.Threshold`, `Tycho.Slices` and the widgets. Percentages raise, and say so.
* **A loss with another name**, such as `nll`, left `Tycho.Kino.Health` all green, whatever it
  did. It now says that the loss is not being checked, and how to name it (`loss:`).
* `Tycho.Kino.Health` took a `halt_on:` with a name that does not exist, `inputs:` of another
  width and, in `Tycho.Health.new/1`, options that are not there: they did nothing, and now
  raise.
* **Why it became NaN**: the advice says whether the loss was climbing before (the learning
  rate) or not (the data).
* In `Tycho.Data`: **labels counted from 1** with names from 0 (each name was that of the class
  before), **test images on another scale** (one side divided by 255), or much lighter or darker,
  ids in a float table that were never seen in training, a column that is **constant in the
  training set only**, or that becomes constant in f32 (a time in seconds), classes that are
  missing from the test set beyond chance, class labels that are NaN, and columns that repeat
  another with NaN in the same rows.
* A numeric target read as classes (`2.0`, `3.0` rooms): the findings on the classes say how to
  tell it otherwise.
* **No better than the average** blamed the features when a few examples hold most of the
  error (a typo in the target, an `inverse:` that turns a large prediction into a huge one): it
  now says how much of the squared error they have and what R² is without them, and when that
  is better than the average, to look at them first.
* **A slice where every wrong answer is**: `Tycho.Slices` gave it a z of 0, and said nothing. Four
  errors of 2000, all in the same 65 rows, are 4.75 standard errors from chance, and Tycho now
  says 4.54: a little less, as the test is meant to. On 672 trainings of 6 tables, 2016 searches, each one agrees with the same
  search done apart in numpy but for 26, where a slice is less than 0.2 from the bound; of
  3698 slices found, none has a z above the exact one.

* **From where to where the best threshold may be**, in `Tycho.Threshold.choose/3` and its
  widget, took the smooth curve at its word: on 960 trainings on public data, the best
  threshold of the rows not seen was in that range 40 to 92 times in 100, the fewer the more
  rows. It is now joined to the thresholds whose cost the counts cannot tell from the lowest:
  87 to 100. So is the range of costs for which a threshold placed by hand is the right one,
  in the widget: it held 74 to 89 times in 100, and now 91 to 100.
* **Rows next to each other that go together**, in `Tycho.Versus` without `group:`: the
  warning looked at how alike the difference of each row is to the next one's. With 20 games
  of 200 positions in a row, where the game moves how much one model errs, the 95% interval
  held the truth 56 times in 100 and the warning came 0 times; with 60 games of 40, 70 and 4.
  It now measures how much more the mean of blocks of neighboring rows varies than that of
  independent rows would, and says by how much the margins may be too narrow: 98 and 100
  times. On independent rows it comes at most once in 100. Rows sorted by class, where the
  margins are right, were told 4 to 98 times in 100 even with the class in `by:`: the groups
  of `by:` are taken out first, and it is 0 or 1 in 200.

**Broke, or lost something**

* `Tycho.Diagnosis.act/2` and `Tycho.Kino.Diagnosis`: an action that raised (a function of
  yours) took down the process that acts, and no action acted after, without a word. A
  `:findings` event holding something other than a map, or a detail that is not text, took
  down the widget too. A failing action is now logged and the others act; such findings
  are left out, or shown as text. `report/3` with something other than a list of maps,
  `act/2` with a key that is not a finding's id, and `loss: nil` (which looked for a loss
  named "") are said or taken as the default.

* `Tycho.Kino.Performance` with `batch_size: "64"` stopped at the first step; 0, −1 or 2.5
  gave samples per second of 0, below 0 or a fraction. `batch_size:` must now be a whole
  number above 0, and `Tycho.Performance.new/1` names the options it does not know (it
  ignored them). Seconds given as whole numbers, in events of one's own, raised an error.

* `Tycho.LRFinder.run/3` with `stop_factor: nil` killed the process that called it; with a
  loss that is not a number from the first step, or `max: 1.0e308`, it raised an
  arithmetic error.

* `Tycho.Search` with `sampler: :halton` and six hyperparameters or more: the dimensions of
  the larger primes rose together when there were fewer trials than the prime (with eight
  and ten trials, two of them moved as one and one covered half of its range); with eight
  or fifteen, the best trial landed 2 to 10 times farther from the optimum than at random
  when what mattered was there. The digits are now scrambled: the best trial lands closer than at random in 40 of
  42 simulated cases. The samples of a seed are not those of before.
* Two `Tycho.Search` runs at once, without `:id`, named their trials alike and heard each
  other's epochs.

* **A recording cut halfway through a write** (the node went down, the disk was full) could not
  be read any more, all of it, nor the folder it was in listed, once a note was added or
  another training recorded to the same file. The half event is now taken off first. A file
  that is damaged some other way is read up to there, with a warning, and
  `Tycho.record/2` no longer writes into a file that is not a recording.
* **A training stopped halfway and started again** under the same name, with `record:`: the
  first recording went on with the events of the second, and became a run of 8 epochs,
  completed, that never was. Each recording is now of its own training, and the one that was
  stopped is `:interrupted`.
* **The same cell evaluated again**: Histograms, Confusion, Decision, Compare and Curves went on
  with the epochs of the training before it. The histograms compared the weights with those
  that the other training started from, Compare added up the epochs of both and Curves drew
  one curve over the other. They start over, as the others did.
* **One epoch of NaN ended the following for good**: `Tycho.Calibration.track/4` and
  `Tycho.Slices.track/4` lost their listener, and the next training was not seen. The epoch is
  left out, with a warning, and the next ones are followed; `Tycho.Regression.track/4` and
  `Tycho.Examples.track/4` do the same with weights of another model.
* **When the weights or the loss become NaN or infinite**, Compare, Examples and Boundary stopped
  following the training, Health and Diagnosis did when it came back from it, and Histograms
  and the attribution of a number stopped drawing. What breaks says so in words (instead of
  "bad argument in arithmetic expression"), goes on with the next good epoch, and
  `Tycho.Landscape` leaves those epochs out of the path and names them (`broken`).
  `Tycho.Kino.Progress` showed the last loss that was a number, as if all was well.
* `stop/1` called twice on a tracker of Examples, Calibration, Regression or Slices exited, and
  so did `result/1` after it, with `:noproc`: the second stop does nothing, and the result says
  that the tracker was stopped.
* `%Axon.ModelState{}` given as `params:` to `Tycho.emit/2`, in a loop without `Tycho.Axon`,
  broke Health and Diagnosis, as did weights kept in a tuple or as tensors by name. A loss given as
  a tensor of one number was "NaN", critical: it goes out as the number.
* A full disk stops the recording, with a message, and not the recorder with a crash.
* **Python**: a full disk raised in `run.step()` and ended the training. The processes of a
  distributed training all wrote to the same file, one over the other: the first one writes.
  A run started again counts its steps from 0.

**Other fixes**

* `Tycho.WhatIf`: the warning that a lower learning rate looks better over a few epochs
  was given for a change that raised it, whenever the training did not declare its
  `hyperparams:`. An experiment now takes the learning rate the optimizer has when its
  branches start, and the warning is given only when the change is known to lower it.
* `Tycho.WhatIf`: an experiment that cannot tell is titled "cannot be told from chance",
  not "no effect beyond chance". Branches that stopped with an error are said in the
  warnings, and `examples/6` says so instead of returning `nil` for ever. `result/3`
  refuses unknown options, `examples/6` a negative `limit:`, and `Tycho.Kino.WhatIf` a
  `changes:` that is not a list.

* `:break` with `:checkpoint` next to it kept the same state twice, as the example of
  `Tycho.Kino.Diagnosis` did; once now.

* The flight recorder's time (0.1 ms a step, more than the whole step of a small network)
  was counted as waiting for data: it is now Tycho's own. A widget said "finished" when one
  run was done and another still trained.

* `Tycho.LRFinder` took the loss of each batch back out of the trainer's running average, in
  32-bit floats: a loss near 0 after larger ones came out wrong, below 0 in 26 of 120 tests
  (on two sets of six), and the test then stopped by its rule for losses below zero, in 5
  of them 1 to 60 steps later. Each point now has the loss of its batch, to the last bit. Options it cannot use (`steps: 10.5`, `stop_factor: 1`, an
  optimizer already built, which keeps its own rate) are said; `suggest/1` takes points in
  any order, with the string keys of recorded events, and leaves out those that are not a
  number. A chart whose place another one took says so, as the other widgets do, and "no
  clear fall" no longer says to try more steps, which was not always the way.

* `Tycho.Search`: `trials:` of 0 raised an arithmetic error with `:latin`, -1 ran nothing,
  2.5 or `nil` raised about ranges; a hyperparameter given twice kept the last silently; an
  empty list of choices became a fixed value; a range to `:inf` raised an arithmetic error;
  `prune_warmup: 2` never stopped anything; a hyperparameter named `value` or `status` lost
  its column in `rows/1`; 0.0 and -0.0 were not a tie in what mattered. Each is now said or
  done as asked. The notebook said pruning saves about half of the time: about 40% there.

* `Tycho.Seeds`: runs without a seed, or with one given twice, were counted once per seed
  (five runs became one, and "too few seeds"); two seeds in common out of twenty made it
  compare two pairs and ask for more seeds, where there were two samples of twenty; values
  near 1e300 raised an arithmetic error, and near 1e-300 were "better by 0"; when every run
  failed it said "run more" instead of the error; `summarize/2` with no runs, or a run
  without `:config`, and `rows/1` of its result, raised obscure errors.

* `Tycho.Data.check/3` took a time that grew with the square of the columns and the rows: a million
  rows of 5 features took 156 seconds, and now 10. Its widget drew all the columns of a table of
  4000, and lost the labels of every row when one was NaN.
* Wrong arguments of `Tycho.Data.check/3` (`samples: 0`, `classes:` as a map, complex numbers) say
  what was expected. The test rows were compared in the type of `x`, so decimals were cut when
  that holds whole numbers: they are now compared in the type that keeps them.
* Wrong arguments of `Tycho.Calibration` (an option that is not there, a label of -1, names as a map,
  a temperature of 0, no rows) and `samples: 0` of every tracker and widget raise, in words.
  `Tycho.Calibration.scale/2` takes logits, which it read as probabilities.
* With one logit per row, a confident mistake (a logit of 17 or more) counted in the NLL as a
  probability of 0, 27.6, whatever it was.
* The findings of `Tycho.Kino.Calibration` are those of the last epoch, and it says so when the slider
  is on another.
* `Tycho.Examples` took logits given to `observe/2` or `emit/3` for probabilities (and gave the
  label a probability of -2.9), and percentages too, and `observe/2` did not take the one column
  of a sigmoid; from Python, `run.examples` takes one column now, and scores that are not between
  0 and 1 as `probs=` raise. One row of NaN made the probabilities of all the others be read as
  logits, there and in Calibration, Threshold and the `:log_loss` of Slices.
* Wrong arguments of `Tycho.Examples` (`confident: 2`, `easy: -1`, an option or a category that is
  not there, labels of other examples, `classes:` as a map) gave an answer as if all was well, or
  an empty list: they raise, in words. Before the first epoch, `analyze/4` said that every example
  was learned.
* The *easy* examples were "candidates for pruning the dataset": on 12 trainings on public data,
  training again without them cost 7 to 74 points of accuracy, where as many rows drawn at random
  cost 0 to 8. The docs say so now.
* `Tycho.LRFinder` stopped at step 11 when the loss starts close to 0, where 4 times the
  lowest one is reached by chance.
* `Tycho.Seeds` said "too few seeds, run more" of a configuration that diverges with nearly all of
  them, and took a NaN returned by the function for a failure.
* `Tycho.Remote.tail/2` with `from: :end` followed nothing at all when it began while an event
  was being written.
* **A pause counted as training**: after one of a minute, `Tycho.Kino.Performance` said that the
  training was waiting for data, and the time left in `Tycho.Kino.Progress` and
  `Tycho.Terminal` was far too long for the next epochs. The next epoch event now says how
  long it was paused (`meta.held`).
* Images with one NaN pixel kept Examples, Confusion and Embeddings from opening, with "not a
  number" for all explanation; it is now drawn as the darkest. `Tycho.Kino.Samples` says in words
  that a generator gave NaN.
* A spike of the loss from an input so large that the square of its gradient does not fit in
  32 bits could not be taken apart by `Tycho.Flight`.
* After a loss above some 10⁹, the steps that followed were reported with impossible losses (a
  squared error of -48): they are only the rounding of Axon's running mean, and are left out.
* `Tycho.Slices` measured class labels of -1 or 1.5 as a regression, on the first column of the
  probabilities; a label with no column was wrong every time; predictions of other rows than `x`,
  `x` with no rows, `features:` or `classes:` as a map and `discover: "yes"` gave errors that did
  not say what was wrong, or none. They raise, in words.
* **The curve of `Tycho.Threshold`** could stop short of its best fit when one of its numbers
  was held at 0: in 69 of 2994 fits on public data, by more than 0.1 of the cross-entropy. It
  changed 2% to 6% of the thresholds, with no harm on average. And a curve that met the cost
  below a probability of 10⁻³⁰ flagged everything, the probabilities of 0 too: with weights 40
  times too large, the mistakes cost twice as much. On 1280 trainings, 87 thresholds moved off
  0, 9 of them cheaper on the rows not seen and none dearer.
* `Tycho.Threshold.move/2` took logits for probabilities, and gave numbers of no meaning: it
  reads them as `curve/3` does, and a list too, and gives probabilities. `at/4` with `nil` for
  a threshold, and no examples at all, say what was expected.
* `Tycho.Versus` counted two runs as good on the rows as one ahead of the other when their
  errors add up to the same in another order (0.1 + 0.2 + 0.3 and 0.3 + 0.2 + 0.1), and said
  "ahead in all 3" seeds where they were even. Errors whose largest is over 10¹⁰⁰ or under
  10⁻¹⁰⁰ broke it with "bad argument in arithmetic expression", and `paired: true` with one
  model on a side said that the counts of runs differed: they raise, in words.
* `Tycho.Regression.metrics/2` measured predictions and targets of different lengths on the
  shorter, an `inverse:` that gives back another shape (a sum) was measured as one example,
  and a single feature given as a vector was never looked at. The first two raise, in words,
  and the feature is looked at. No rows, an `inverse:` that is not a function of one tensor and
  `features:` as a map or a string say what was expected.

## 0.3.0 (2026-12-10)

Worth updating for what 0.2.0 says with confidence and is wrong: a model with nearly all of its
answers for a rare class wrong was "well calibrated", stopping at the best loss was advised where
it cost accuracy, examples of a class not learned were "probably mislabeled", and the
learning-rate finder often suggested a rate far too small. The details are below.

**New**

* **From which probability on to answer yes**: `Tycho.Threshold` and `Tycho.Kino.Threshold`.
  For every threshold, how many of a class are found and how many false alarms come with them;
  chosen by what each mistake costs, the share to find, the share to get right or the share
  there is time to look at, for two classes or one against the others. With a cost it fits a
  smooth curve and says from where to where the best threshold may be, as the count of the
  validation set is mostly luck with few examples. On card payments where a missed fraud costs
  50 false alarms, the mistakes cost 442 on average and not 624, with no training.
  `Tycho.Threshold.move/2` shows any other widget at that threshold, and
  `notebooks/threshold.livemd` does all of this.
* **The confidence, answer by answer.** `Tycho.Calibration` said "well calibrated" of a model
  that says 71% when it answers "fraud" and is right 10% of the time: frauds are 1 payment in
  600, and the average does not see them. It now compares the two for each answer, says which
  ones are off and why a weight in the loss does it, with the formula that takes the weight
  back. `answers` has `right` and `said`. It also says when too few rows of a rare class are
  among those followed.
* **LSTM and GRU that learn from their last step alone**: with Nx before 1.0 their gradient
  stops there, without an error. `Tycho.Kino.Health` says so (`last_step_only`, critical) and
  how to fix it. Asked for the first of 10 numbers, three trainings went from 57% to 62% right
  to 90% to 95%.
* **An accuracy no better than one answer for all** is told by `Tycho.Kino.Health`
  (`one_class`), and no longer "Nothing serious found" of a network that is 99.88% right
  and finds 7 of 57 frauds. Epoch events with `validation:` carry `baseline`.
* **Ids never seen in training** (`unseen`) in the data check: a test set where 85% of the
  ratings are from users the network knows nothing of had no finding.
* **Why this number**: `task: :regression` in `Tycho.Attribution`, and by itself in
  `Tycho.Kino.Attribution`, explains the number predicted, in its units.
* **Ids that are not words** (a user, a movie): `Tycho.Attribution` takes rows of `x` as the
  `baseline:` of `:occlusion` and averages over them, as there is no "no user"
  (`baseline: :rows` in the widget, by itself for ids with `features:`).
* **Series**: windows `{n, steps, features}` are no longer taken for images, and their columns
  are called "temp (step 3)" wherever there are `features:`.
* `validation:` takes the map of a model with several inputs.
* The data check tells of columns that repeat another (`same_columns`), and names the column
  of features that share a name.
* **Texts**: when `x` holds the ids of words, `text:` says what each row says (a string or the
  tokens of each, or a function of the row), and Examples, Confusion, Embeddings, Regression,
  Slices, Versus, Data and Attribution show the sentences in place of the ids.
  * **What each word weighs** in a prediction: `method: :occlusion` in `Tycho.Attribution` takes
    out one input at a time, which needs no gradient and so works on ids.
    `Tycho.Kino.Attribution` colors the words by it, and a table has it as "One at a time".
    `result.without` is the probability of the class without each input.
  * **Slices by word and by length**, searched without asking: "class = positive and the text
    has “n't”". `by: :length` and `by: {:word, ["not", "never"]}` ask for them, and what is
    found comes with some of its sentences (`:examples`).
  * **Different texts that became the same row**: with `text:` and `test_text:`, the data check
    takes for copies only the rows that say the same, and tells apart those that only share
    their ids, which looked like wrong labels.
  * `notebooks/texts.livemd` does all of this on film reviews.
* **`Tycho.Versus` counts the luck of the seed**: several runs of each, `[old: [run_1, run_2,
  run_3], new: [...]]` in `models/4` and `compare/2`, compare two ways of training and not two
  trained models. The margin is over the examples and over the runs, `paired: true` says that
  they share their seeds, and the result tells apart what holds for the training from what
  holds for these runs only ("new does better in these runs, but another seed could change
  it"), also in the groups and the slices, with about how many runs it would take. A model as
  it is can be compared with the runs of a training. `Tycho.Kino.Versus` draws each run.
* With one model of each, `Tycho.Versus` now says that the result is about those two models
  and not about how they were trained, in its text, in its docs and in the widget. The same
  training repeated with another seed was "better" in up to 74% of the pairs, the more
  examples the more often, and only the end of a guide warned of it.
* **A widget behind a fast training sees the way, and not only its two ends.** One that takes
  longer with an epoch than the training does used to skip to the newest: of 200 epochs in one
  second, `Tycho.Kino.Calibration` saw 3, and said that the confidence outgrew correctness
  "from epoch 0". Now up to 24 epochs wait for it, evenly spaced, as long as it can handle them
  in two seconds and they take no more than 64 MB.
* `Tycho.Versus` is faster: 20 thousand examples took 1.5 s and take 0.2.
* **The data check sees a feature that gives the class away** (`target_leak`, until now only
  for numeric targets): by its AUC, and by how many rows a rule on it alone gets right. The
  report has every feature under `:separations`, and the Classes tab the first ten.
* **The data check compares the classes of train and test** (`class_shift`): shares further
  apart than a random split leaves them.
* **Ids of words are not measures**: a table of integers that looks like ids gets no findings
  about scales, extreme values, constant columns or drift, and the slices are not searched by
  ranges of them ("word 7 ≤ 412"). `tokens:` in `Tycho.Data.check/3` and its widget, and
  `discover: true` in `Tycho.Slices`, when the guess is wrong.
* **The one column of a sigmoid is understood** wherever predictions are given:
  `Tycho.Slices.find/4`, `Tycho.Calibration` and `Tycho.Examples.emit/3`. `Tycho.Calibration`
  also takes its labels as a tensor or one-hot rows.
* **`error: :log_loss`** in `Tycho.Slices` and `Tycho.Versus.models/4`: the loss of a
  classifier, which also counts how sure a wrong answer was.
* `Tycho.Calibration.observe/3` gives the `:findings` of a model already trained.
* **`Tycho.Regression` says what stands out, in words**: too much or too little on average (and
  whether it is the model or the `inverse:` that is off), errors that lean or bend with the
  prediction, that follow a feature, or that grow with the value, a capped target or a few
  examples that hold most of the error, negative predictions of a target that never is, an
  error that was lower at an earlier epoch, a model no better than the average. In
  `Tycho.Kino.Regression`, where "show it" puts the feature in its chart, in the diagnosis,
  the terminal and the report, and in the `:findings` of `result/1`.
* `Tycho.Regression.find/4`: the same for a model already trained, from its predictions.
  `track/4` takes `features:`.
* The terminal prints what calibration, regression and slices found with its numbers, and not
  only its title and what to try.
* **The same person (patient, game, machine) in train and test**: `group:` and `test_group:` in
  `Tycho.Data.check/3` and `Tycho.Kino.Data` say whose each row is, and the check says how many
  test rows are of someone the model has already seen. On a public set of voices, a random
  split got 89.3% right and a split by person 81.0%.
* **Images almost the same in train and test**: the data check finds the photos resized,
  compressed again, cropped, mirrored or taken twice, which no comparison of bytes does, and
  shows the pairs side by side. An image is compared with its own neighbors and not with a
  threshold, which depends on the images. It also says when they come in groups, such as the
  frames of a video, and how large. Without a test set, it looks for them among all the images.
  On CIFAR-10 it finds 621 of the 10 thousand test images, about 20 of them only alike. It
  needs a backend such as EXLA; `near: true` or `false` decides it.
* **A model with one answer is no longer "well calibrated"**: `Tycho.Calibration` says when
  every example gets the same answer, which classes are never the answer, and when the accuracy
  is no better than always saying the commonest. `classes:` in `track/4` and `measure/3` names
  them, and `answers` has the count of each.
* **Stopping early is not always the advice**: with an accuracy among the metrics, the
  overfitting alert of `Tycho.Kino.Health` says what it was at the epoch of the best loss and
  what it is now, and the same for the confidence that outgrows correctness. On questions of 50
  types, stopping where the loss was best, as both advised, cost 6 points of accuracy.
* **Slices in wide tables** (over 200 columns), which were never searched: one condition at a
  time, when the columns have names or with `discover: true`. The findings say what was searched
  and what was not, also in `Tycho.Versus`.
* **Many classes**: past 12, the confusion matrix has small cells, names on the side and the
  list of the pairs most often confused. `Tycho.Kino.Embeddings` tells the ninth class from the
  first by the shape of its points, and a click on a class in the legend shows it alone.
* The data check warns of a table with more columns than rows, of a training set with one class
  only and of a target that never changes.

**Changed: fewer false alarms**

* A group that "got worse while the average held" is now told by comparing the last quarter
  of the epochs with its best quarter before, and not with its 3 best epochs, which are lucky
  for some group every time. All the groups told of are compared with the same moment, so two
  classes that only trade errors are no longer both said to get worse, and the finding says
  which group improved meanwhile.
* Waiting for data, Tycho's own events and the work after each epoch are notes, and not
  warnings, until they have taken 5 seconds in all. The finding says how much it was.
* A noisy loss and a plateau are not told once less than 3% of the first loss is left, nor
  very large updates in an epoch whose loss fell.
* Copied test rows are critical from 5% of the test set, a warning from 1%, and a note below.
* "Train and test differ" and "The target differs between train and test" also have to be more
  than chance does with that many rows. With 160 rows to train on and 40 to test, all drawn
  alike, the second was said in 85% of the sets.
* `Tycho.Regression` says "Nothing stands out in the errors" from 50 examples on: with fewer it
  does not look for patterns, and says so.
* A target is capped when its last value holds 3 times the rows of the ones next to it: a
  count has many rows at 1 and nothing was cut. A flag that is rarely on is no longer an
  extreme value.
* Classes with names (`classes:`), or with `task: :classification`, are classes however many:
  past 20 they were read as a numeric target, or not at all.
* "Probably mislabeled" is not said of a class the model prefers another to in most examples:
  it has not learned the class. Of 1000 photos of skin, two thirds of them moles, 174 were
  called so, and not one was a mole. `unlearned` in the result of `Tycho.Examples` has these classes, and the widget
  opens on the first tab with any example.
* A class did not "get worse" when, before, it was the answer to nearly everything, nor by the
  few examples it takes to go from 97% to 100% wrong.
* "Temperature 1.1 would fix most of it" is said when the ECE would at least halve, "part of it"
  from a fifth less, and nothing when it would change nothing. Of a model that is already well
  calibrated, that it "would bring it closer still".
* `Tycho.Kino.Attribution` starts from the mean of the rows for tables (`baseline: :mean`),
  and not from zeros, an example that cannot exist when the features are in their own units.
  Images still start from black.

**Fixed**

* **Recurrent layers** broke the map of the network, the embeddings and the convolutions
  (`Tycho.Kino.Graph`, `Embeddings`, `Conv`), and were missing without a word from the gradient
  flow, the histograms and the size of the updates. In the map, an LSTM is one box.
* **A model that predicts a number from 1 to 5** was read as a classifier that is nearly always
  wrong ("accuracy 6.7%"), and so were its errors in the slices and in `Tycho.Versus`. Slices,
  Versus and What if see that it has one output; Confusion, Examples and Calibration say that
  they need classes, and which widget does not.
* A label beyond the classes of the model raises, with the label and how many there are.
* `Tycho.LRFinder` often suggested a rate far too small: the steepest descent was the slope
  between two neighbors, mostly noise. In 102 of 480 tests, over six trainings, its rate learned
  less than half of what the best one does. The suggestion is now a tenth of the rate of the
  lowest loss, and `steepest` the slope of a line through a fifth of the test.
* The same test now says when the loss did not clearly fall (`clear: false`, and "no clear fall"
  in the chart) instead of suggesting a rate by chance. Every rate that was bad with the new
  rule came from such a test; with more `:steps`, they fall.
* In a narrow `Tycho.Kino.Graph`, the names and the activations of the layers overlapped.
* `Tycho.Slices.find/4` took every prediction given as one column for class 0, without a
  word: the errors it found were of a model that always says no. `find/4` with a function in
  `error:` now gets two probabilities there, as `track/4` did.
* The findings of the last epoch were missing from a recording, and so from its report: the
  calibration and slices widgets report a moment after the epoch, when the recording had
  closed. At the end of a run the training now waits for them (up to 10 seconds each).
* The data check said nothing of a NaN in the test set or in a numeric target. Without EXLA it
  took 28 seconds on MNIST, nearly all of them looking for NaN in the training set: now 2.5.
* `Tycho.Slices` said nothing when a prediction was NaN, or took it for class 0.
* `Tycho.Calibration` took the logits of several classes for probabilities when they were given
  to `measure/3`, `observe/3` or `temperature/3`. They are told apart, as with one column.
* `Tycho.Versus` could tell the group of a class twice, with two answers.
* `Tycho.Calibration.scale/2` returned ones for a single column.
* `Tycho.Attribution` failed to compile for ids looked up in an embedding, which have no
  gradient: it takes them out one at a time, and says why when asked for a gradient.
* An option given twice was refused as unknown.
* `Tycho.Kino.Embeddings` cut the points beyond the edge of the plot.
* `Tycho.Kino.Embeddings` and `Tycho.Kino.Conv` raised on any network with a layer that takes two
  others, such as `Axon.add`: residual networks and transformers.
* The ninth and tenth classes or series had no color in the legend and the color of another one
  in the plot, in eight widgets.
* The recipe to standardize inside the model, in a guide, lost the columns with very small
  values: their squares do not fit in f32. The data check says when a table has them.
* `Tycho.Versus` wrote "0.0" for a small difference, and when it said how much more data would
  show a difference it left out that it takes more runs of each as well.
* The hint of `Tycho.Performance` suggested EXLA to who was using it.
* The error of a target that is not finite after `inverse:` says that this is why.
* The first and last labels of the axis of `Tycho.Kino.Versus` could be cut.

## 0.2.0 (2026-12-10)

Nothing was removed, and recordings made by 0.1 still open. A few numbers can look different
on the same training: *Changed* and *Fixed* below say which, and why.

**New**

* **Two models on the same examples**: `Tycho.Versus` compares their errors one by one. It
  says which one errs less, by how much and how sure that is (`group:` counts the rows that
  go together as one), and searches where each beats the other, which two averages hide.
  `models/4` takes the models, `compare/2` errors you already have, and `Tycho.Kino.Versus`
  draws the result.
* **What if, for a training written by hand**: `Tycho.Loop` takes the function that trains one
  epoch and the state it starts from, and `Tycho.Fork.start/2`, `Tycho.WhatIf` and their
  widgets work on it as on a loop of Axon, also where Axon is not installed. The two branches
  of a pair draw the same luck (`:rand`, or `Tycho.Loop.key/1`), a change of a setting the
  training does not have is refused, and it is paused, stopped, checkpointed and trained on
  from a checkpoint as well.
* **Which way a metric is better can be said**: `modes: [regret: :min]` in
  `Tycho.Axon.attach/2` (`modes={"regret": "min"}` in Python). It goes with the run's events
  and recordings, so the best checkpoint, the curves, the comparisons, the runs table, the
  reports, the forks, the searches and the experiments all agree. `Tycho.Kino.Curves` and
  `Tycho.Kino.Compare` take `modes:` too, `Tycho.Runs.annotate/2` says it for a run already
  recorded, and `Tycho.WhatIf` takes `mode:` next to `metric:`.
* **Rows that go together** in `Tycho.Slices` and `Tycho.Kino.Slices`: `group: {"game", ids}`
  says which rows are of the same game, patient or video. Their errors are alike, so taken
  one by one chance looks like a finding. With it each slice gets a permutation test over
  the groups, the uncertainty of the bars is over them, and the findings say how many they
  come from. Without it, a slice found among errors that look like that says so.
* **Any error in `Tycho.Slices`**, the larger the worse, negative too:
  `Tycho.Slices.from_errors/3` takes one per row, as it is, and `error: fn prediction, truth
  -> ... end` measures it in `find/4`, `track/4` and the widget, live. `metric:` names it.
* **`confirm: 0.5`** keeps part of the rows aside and measures there each slice found: the
  finding says both errors and whether it held. The rows of a `group:` stay on one side.
* **A function in place of the model** in every widget and analysis that predicts: `fn params,
  x -> output end`, or `fn params, x, rows -> output end` with the index of each row, for what
  is not in the network, such as the moves a game allows (see *When the model is not the
  whole prediction* in Getting started).
* **Dead neurons**: `Tycho.Health` and `Tycho.Kino.Health` say it from a quarter of a ReLU
  layer (`some_dead`, a note), not only from half (`dead`, a warning), and `dead: 0.3` moves
  the limit. The counts say on how many rows they are, as on more of them there are fewer.
* `Tycho.Kino.Histograms` takes `samples:` (a number, or `:all`).

**Changed**

* More metrics are known to be better when lower: `regret`, `cost`, `distance`, `divergence`,
  `cross_entropy`, `nll`, `wer`, `brier`... Only `loss`, `error`, `mse`, `mae` and
  `perplexity` were. The best epoch and the best checkpoint of such a metric are now its
  lowest.
* A metric whose name says nothing is still taken as better when higher, but no longer in
  silence: what shows it says "highest" instead of "best", and a checkpoint or a fork that
  decides by it logs a warning.
* `Tycho.Kino.Histograms`, `Tycho.Landscape` and `Tycho.Sharpness` take their `samples:`
  evenly spaced, as everything else does. They used the first rows, which in sorted data are
  all alike.

**Fixed**

* Without `group:`, `Tycho.Slices` told slices from chance as if the errors were normal. When
  few rows are wrong, or a few are wrong by far more than the rest, chance alone passed: up to
  25% of the searches found a slice in errors that depended on nothing, where the docs promise
  5%. The test now takes the errors as they are, and stays under it. Some of the slices
  that 0.1 found may be gone.
* The linear probe of `Tycho.Embeddings.linear/2` (the line under `Tycho.Kino.Embeddings`)
  was judged on the rows it was fitted on, so a wide layer of noise looked separable: 62%
  right with 10 classes drawn at random. Each row is now judged by the fit without it. The
  numbers are lower than before, most of all in wide layers.
* A loss that became NaN raised nothing in a training that reports epochs and no steps.
* The branches of a `Tycho.Fork` trained on the default Nx backend and compiler, not on those
  set in the process of the training they came from.
* A checkpoint kept the tensors of a struct that is not an `Nx.Container` where they were, so
  one on an accelerator could not be read back from a recording.
* A training stopped by `Tycho.Control` (a button, the pruning of `Tycho.Search`) and written
  by hand stopped again at its first check when run again, and the trials of a new search
  with it, as their names repeat. A `:start` event now clears what was asked before it, and so
  do `Tycho.Search` and `Tycho.Seeds` before each training. The docs said that `prune:` needs
  `Tycho.Axon.attach/2`: `Tycho.Control.check/1` is enough.
* `Tycho.Terminal.start(health: false)` stopped at the first event.

## 0.1.1 (2026-12-09)

* Fixed: with `donate_state?: true` (an option of `Axon.Loop.run/4` in Axon 0.9) and EXLA, the
  first loss spike found by `flight: true` stopped the training. The spike is now recorded
  with the reason it cannot be taken apart, and the training goes on.
* A widget whose place is taken by another one of its kind now says that it no longer
  follows the training, and how to keep both. `Tycho.listen/3` takes `replaced:`, a function
  called when that happens.
* The neuron view of `Tycho.Kino.Graph` fits narrow pages: the names and values of the
  outputs are no longer cut at the right.

## 0.1.0 (2026-12-09)

First release.
