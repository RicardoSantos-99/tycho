# Before training: is the data sound?

Many trainings fail before the first epoch, because of the data: a NaN that turns the
loss into NaN, a feature in dollars beside one in fractions, a class too rare for the
loss to care about, test rows that are also in the training set. None of these raise
an error. Check before training:

```elixir
Tycho.Kino.Data.new(x, y, test: {x_test, y_test}, features: names, classes: classes)
```

![The data check: findings in order of severity, each with what to do, and the classes in train and test](images/data.png)

The widget lists what deserves attention first, most serious first, each with what to
do about it. The tabs below hold the details:

* **Classes**: rows per class in train and test, each as a share of its own set, so
  the two can be compared at a glance. Below, for tables, what each feature says about the
  class by itself: its AUC, and how many rows a rule on it alone gets right.
* **Labels**, in place of the classes when a row has several (`y` with a column of 0 and 1 for
  each): the rows that have each one in train and test, how many a row has, how many rows have
  none, and the label that each feature says the most about.
* **Features** (tables): one row per feature with a small histogram, the range, mean,
  standard deviation, NaN count and the largest |z|, flagged when constant, extreme or
  drifting between train and test. Click one for a larger histogram with the train and
  test means marked.
* **Pixels** (images): the distribution of all pixel values, and the mean image of each
  class. A blurry but clear shape means the class is drawn consistently; a frame or a
  mark only one class has is worth a look, because the network will use it.
* **Duplicates & leakage**: identical training rows, the groups whose labels disagree
  (no model can get those right), and test rows copied from training (the test score
  counts them as new). Shown as values or as pictures.
* **Outliers**: the rows furthest from the rest. For tables, by the largest |z| of
  their values; for images, by the distance to the mean image of their class.

| Finding | Why it matters | What to do |
|---|---|---|
| The same person (game, machine...) in train and test | the model can learn to recognize who it is instead of what is asked | split by person: [below](#the-same-person-on-both-sides) |
| Test rows also in training | the test score overstates how the model does on new data | remove them from one side: [when they are copies](#equal-rows-that-nobody-copied) |
| Test images on another scale | one side was divided by 255, or standardized, and the other was not | prepare both with the same function |
| Labels that no name was given for | counted from 1, each name is that of another class, and the last class has no output | subtract 1 from them |
| Test images that look almost the same as a training one | a photo resized, cropped or taken twice is not new to the model | keep each pair on one side: [below](#almost-the-same-image) |
| Images that come in groups | the frames of a video, or copies altered before the split: the test set has been seen | split by video, and augment after the split |
| A feature that gives the class or the target away | it may be measured after the fact, and not be there when predicting | ask when it is known; drop it, or take a rule on it as the score to beat |
| Other shares of the classes in the test set | the probabilities and the threshold learned are off there, and the two accuracies cannot be compared | look at the recall of each class; check the split |
| NaN or infinite values, in the training set, the test set or the target | one NaN in a batch makes the loss NaN | fill (the training mean, a flag column) or drop |
| One class only, or a target that never changes | there is nothing to learn | was the file sorted, and only its start read? |
| Rows in blocks of one class, or in the order of the target | a batch then holds one answer or a few, and the model forgets the others | shuffle them once, `x` and `y` together, before splitting |
| Identical rows, different labels | no model can get them all right | find the wrong label, or drop them |
| Identical rows whose labels agree no more often than those of any two rows | `x` and `y` are out of step: shuffled, sorted or joined apart | go back to where the two were made |
| Train and test differ | the test set does not look like the training set | check how the split was made |
| A feature spreads otherwise in the test set | a column in cents on one side, or standardized with other numbers, and the mean may stay the same | use the mean and the standard deviation of the training set on both sides |
| A number that may stand for a missing value | -999 or 99999 (or 0, in a column that never comes near it) is taken for a measure, and moves the mean and the standard deviation | the mean of the others in its place, and a column that says where it was |
| Extreme values | a typo, a unit error or a long tail | look at the rows; fix, clip or take a log |
| Very different scales | gradient descent struggles | standardize each feature, [inside the model](for_whom_does_it_fail.md#give-it-the-data-in-its-own-units) to keep reading it in its own units |
| Unbalanced classes | accuracy can look fine while rare classes are ignored | watch per-class recall; class weights or resampling |
| Labels that no training row has, or that all of them have | the model learns to always say no, or yes, to them | were only some of the rows read? Else leave their columns out |
| Two labels always in the same rows | one says nothing that the other does not | a column copied twice, or two names for one thing: keep one |
| Labels in very few rows | they are hardly ever answered, and the share of right answers does not show it | look at the average precision of each; more rows of them |
| Duplicated rows | copies weigh more in the loss | usually harmless; many of them mean a join or append went wrong |
| Values of an id never seen in training | a user or a movie the network knows nothing of | measure those rows apart: [below](#ids-it-has-never-seen) |
| Columns that repeat another | what the network gives to one is shared between the two, and each looks half as important | drop one |
| Constant features | no information; if the test set has other values there, they move the prediction at random | drop them |
| Features with one value, or none | a flag written as 1 or left blank: the blank may say as much as the 1 | put a number in its place, such as 0 |
| A few rows make a feature follow the target | the row of the totals at the end of a file, or -999 in both columns, is enough for a correlation near 1 | look at the largest and the smallest values |
| Features that stop changing in f32 | a time in seconds since 1970 has more digits than f32 keeps | subtract the first before converting |
| More columns than rows | a network can tell the training rows apart by chance alone | fewer columns, a strong weight decay, and a test set that is not touched |
| Pixels not scaled | networks train better on inputs around 0 to 1 | divide by 255, or for values below 0 (decibels) take away the mean and divide by the standard deviation, in the test set as well |

`Tycho.Data.check/3` returns the same report as a map, without Kino: useful in a
script, or in a test that should fail when the data goes bad.

Statistics, histograms, outliers and mean images come from a sample of the rows
(`samples:`, a million values by default, about 1300 MNIST digits); NaN, duplicates,
leakage and class counts always cover every row. On the binary backend all of MNIST,
train and test, takes two or three seconds. Duplicates are exact copies, byte for byte; images
also have [near copies](#almost-the-same-image).

A value is extreme from 6 standard deviations on. Among fewer than 38 rows none can be that far,
however wrong, as it widens the standard deviation itself. Those show in the histograms.

A code for "not known" is looked for apart: the same number in three rows or more, at one end of a
feature. It has to be one of those used for it (-999, 9999, or -1 where the others count from 0)
or to be much further from the others than they are from each other. In a table of the census of
1994, *capital-gain is 99999 in 159 rows (0.5%), and no other value is above 41310*. A code
between the other values, such as a 0 for an age, is not found.

Whole numbers are read as classes up to 20 different ones, and as a numeric target beyond
that. With names (`classes:`) or `task: :classification` they are classes however many.

## Equal rows that nobody copied

In a table of few columns with few values each, two people are often the same row. In the
census of `notebooks/slices.livemd`, 3065 of the 15060 test rows are equal to a training row,
and by a column left out of the table all but 25 of them are other people: there are many
married men of 40 who finished high school and work 40 hours a week. The check estimates how
many equal rows chance makes in the table at hand, and when that may explain them they are a
note, *Test rows equal to a training one*, and not a leak. A note, and not a clean bill: the
estimate is a rough one, and in such a table a few rows repeated before the split look like
all the others. One column that hardly repeats,
such as an amount in cents, and chance explains none: they are copies, unless nearly all of
them are the same few rows, each many times in the training set. Those are how whoever has
nothing written looks (a customer who never bought, a blank form), and they are a note too.

In a table like that census the training set says how many to expect: of its own rows, 21.3%
have an equal one. With one test row in ten copied on purpose, there are too many:

> **Test rows also in the training set.** 4245 of the 15060 test rows (28.2%) have the same
> values as a training row. Chance makes about 3214 of them, as often as within the training
> set.

Few copies hide among the others: of ten draws with 5% of the test rows copied it was told in
all, and of ten with 3% in none. If no two rows should be of the same person, keep the column that
says who it is, and give it as `group:`.

## The same person on both sides

In a public dataset on Parkinson's disease, 252 people had their voice recorded, three times
each. Split the 756 recordings at random, as one does with any table, and some 178 of the 189
test rows are of people who are also in the training set. The network gets 89.3% of them right.
Split by person, it gets 81.0% (8 trainings of each): the rest was knowing the voice, and not
the disease. Both look like sound splits, with no row repeated. Only who made the recording
tells them apart, so say it:

```elixir
Tycho.Kino.Data.new(x, y,
  test: {x_test, y_test},
  group: {"person", person},
  test_group: test_person
)
```

> **The same person in train and test.** 180 of the 189 test rows (95.2%) are of a person with
> rows in the training set too: 138 of the 141 in the test set (10, 60, 69, 125, 110...).

`group:` takes a label per row of `x` (a list or a tensor) and `test_group:` one per row of
the test set. A column of `x`, `{:feature, "id"}`, or a function of the row answers for both.
Without a test set it says how many different ones there are, which is how many independent
examples a split has to deal out. The same `group:` goes in `Tycho.Slices` and
`Tycho.Versus`, whose margins count people and not recordings.

The split itself, by person:

```elixir
{test_people, _} = person |> Enum.uniq() |> Enum.shuffle() |> Enum.split(63)
test_people = MapSet.new(test_people)

{test_rows, train_rows} =
  person
  |> Enum.with_index()
  |> Enum.split_with(fn {p, _} -> MapSet.member?(test_people, p) end)

x_test = Nx.take(x, Nx.tensor(Enum.map(test_rows, &elem(&1, 1))))
```

## Almost the same image

A photo compressed again, resized, cropped, mirrored or taken twice is a copy that no
comparison of bytes finds. With a backend such as EXLA, the check looks for them too: test
images almost the same as a training one, and, before there is a test set, images almost the
same as another. The *Duplicates & leakage* tab shows the pairs side by side.

How alike is too alike depends on the images. Among the photos of skin of DermaMNIST, two
different moles can correlate at 0.99, and two photos of the same one at 0.92, so no single
threshold tells them apart. Each image is compared with its own neighbors instead: it
is a copy when the nearest is much closer than the next ones allow. In the validation set
that comes with those photos, it finds that of 1003 images

> 28 (2.8%) have a training image far closer than chance brings two images of this set.

All of them are, to the eye, the same spot photographed twice. Below them the tab shows the
twelve next most alike, which it does not vouch for, and where there are more.

It compares averages of 8 by 8 parts of each image, so two plain or simple images can pass for
one. Of 3 thousand satellite photos of [EuroSAT](https://zenodo.org/records/7711810) it names 28
as too close to one of the 12 thousand of the training set, and only 2 to 4 are the same place: the
others are open sea, and fields and rivers that look alike. So look at the pairs before you move
any.

A doubtful pair counts for more where there are many clear ones, so what it finds depends on
that too. From copies altered on purpose and mixed with the images of three sets (photos of
skin, X-rays, handwritten digits, all of 28 by 28), one by itself and 300 together:

| Altered by | One is found | Of 300, found |
|---|---|---|
| contrast, noise, mirrored, moved by 2 pixels | 99 to 100% | 100% |
| brightness | 90 to 100% | 98 to 100% |
| cropped by 10% | 83 to 100% | 99 to 100% |
| compressed to JPEG at quality 30 | 57 to 98% | 96 to 100% |
| reduced to 14 by 14 and enlarged again | 0 to 77% | 0 to 100% |
| cropped by 20%, turned by 10 degrees | 0 to 7% | 0 to 56% |

None of the 10 thousand test digits of MNIST, which has no copies, was taken for one.

CIFAR-10 is known for its copies: [Barz and Denzler](https://arxiv.org/abs/1902.00423) counted
286 test images with one in the training set. With `near: true` the check finds 621 of the 10
thousand: the same photo, or the same scene a moment later. Looking at all the pairs, about 20
are of two things only alike, most of them planes and birds against a plain sky. It misses
some as well. Of the 300 test images in which a small network trained on the set sees the
clearest copies, the check has 293; further down the list of the network there are dozens more,
with another crop or pose, or with a dozen copies in the training set.

When nearly every image has many copies, as the frames of a video do, close neighbors are the
rule and none stands out. That shows in the distances as a whole, and the check says it, with
the size of the groups: *Most test images have many training images almost the same*. Split by
video, and say which rows go together with `group:`. The same happens to a set that was
augmented before the split.

Very small images have little to compare. In digits of 8 by 8 pixels it found every copy made
brighter or mirrored, 71 of 400 with the least noise they can have, and none moved by one pixel.

It takes at least 500 images, and compares 50 million pairs at most, in a few seconds: on a
larger set it looks at some of the test images, and says how many. `near: true` looks at all of
them, also without such a backend, where it takes minutes or hours; `near: false` does not
look.

## A feature that knows too much

The finding to take most seriously is the one that looks like good news. In a public
dataset of telephone customers, predicting who leaves is 84% right with what is known of
them, and 97% right with two more columns: a satisfaction score, with nothing on when it
was asked, and a churn score, which is the output of another model. Nothing in the training
shows it: the loss falls, train and test agree. The check does:

> **Features that almost give the class away.** With one feature alone, a rule gets right
> 93.9% of the rows (Satisfaction Score, AUC 0.949), 87.1% of the rows (Churn Score, AUC
> 0.941). Always saying the most common class gets 73.5%.

It cannot know when a column is measured. You can: would it be there, with that value, at
the moment the model has to answer?

With a numeric target the finding goes by the correlation: from 0.95 on a feature *almost gives
the target away*, and from 0.975 on it *gives* it. If it is known in time, as the demand of an
hour before is, nothing is wrong, and it is the score to beat.

With a rare class no rule gets more rows right than always saying the most common one, and the
finding goes by the order alone: how often a row of one class has a higher value than a row of
the other (the AUC).

## Ids it has never seen

A user, a movie or a product goes into a network as an id, and the network looks up what it
has learned of it. Of one that is not in the training set it has learned nothing: what it
looks up is still what chance gave at the start. In the 100 thousand ratings of MovieLens, a
random split leaves hardly any of those in the test set. Split by date, as a recommender is
used, most of the test ratings are from users who came later:

> **Values of user never seen in training.** 17048 of the 20000 test rows (85.2%) have a value
> of user that no training row has: 192 different ones.

With the random split, a small network had a squared error of 0.85 on the test ratings, and
always answering the mean one of 1.26. With the split by date the same network had 2.22,
against 1.25. Measure those rows apart. If new ids will come in use, train one that stands for
all of them, or give the network something else it can know of them.

It is said from 5% of the test rows on, for the words of a text and for columns of whole numbers
whose values repeat (5 rows each, on average), in tables of up to 50 columns. Some new values
come by chance, as the oldest person in the test set does. The training set tells how many: as
many as its own rows with a value that no other row has. Only what goes beyond that is said.

## Series

Windows of a series, `{windows, steps, features}`, get a row per feature and step: with
`features: ["temp", "wind"]`, "temp (step 3)". A shape like `{n, 28, 28}` is read as images,
and one with a side under 16 and the other more than twice as long as a series. `image: true`
or `false` decides it.

## Text, and other ids

The words of a text are ids, and ids are names: word 9000 is not an extreme value, nor far
from word 12. A table of integers from 0 to beyond 255, all the columns on about the same
scale and without names, is read as ids, and only what makes sense for them is checked:
classes, copies and leakage. The widget says when it did that; `tokens: true` or
`tokens: false` decides it.

Say what each row says, and the copies are those of the texts and not of their ids:

```elixir
Tycho.Kino.Data.new(x, y, text: sentences, test: {x_test, y_test}, test_text: test_sentences)
```

Two sentences whose words are not in the vocabulary, or that are cut at the same word, become
the same row. In the 6920 sentences of SST-2, 11 rows hold the ids of another sentence: “a
well-executed spy-thriller .” and “a reality-snubbing hodgepodge .” are the same to the
network, and one is positive and the other negative. Without the sentences that looks like a
wrong label. With them it is what it is, *Different texts became the same row*: a larger
vocabulary, pieces of words or a longer row can tell them apart, and a longer training cannot.

Notebook: [`data_check.livemd`](https://github.com/RicardoSantos-99/tycho/blob/main/notebooks/data_check.livemd).
