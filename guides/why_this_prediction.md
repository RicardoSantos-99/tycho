# Why this prediction?

The other widgets look at the whole training. These two look at one input at a time:
which parts of it the network used.

## Which inputs pushed it

```elixir
Tycho.Kino.Attribution.new(model, x_test, y: y_test, classes: Enum.map(0..9, &to_string/1))
```

![The pixels that pushed a digit toward its class, in blue, and away from it, in red](images/attribution.png)

Pick one of a few examples (`examples:`, 12 by default) and a method. Images get a map
over the picture, blue where the input pushed toward the class and red where it pushed
away; other inputs get one signed bar per feature (name them with `features:`). The
prediction is beside it: click a class to explain that one instead, for instance the
runner-up of a mistake. A slider goes back through the epochs.

The three methods, all computed with `Nx.Defn.grad` on the model's score for the class
(before the final softmax or sigmoid, whose gradient vanishes where it saturates):

* **Integrated gradients** (default): the gradient averaged along the straight path
  from a baseline to the example, times the difference. The attributions add up to how
  much the score changed from the baseline to the example, and the widget checks it. The
  baseline should be an example with nothing to say: for an image a black one, for a table
  the mean of each feature (nobody has an age and an income of 0). An input equal to the
  baseline gets nothing, so a black pixel is never blamed or credited: with `baseline:`
  another reference can be given.
* **Gradient × input**: the first-order version of the same idea, cheaper and rougher.
* **Gradient**: the classic saliency map, how much the score would move if one input
  changed a little. Noisy, but it covers every input, including the black background.

On pictures where a bright square, anywhere, makes the class, integrated gradients put half to
three quarters of the map on the square, which is 6% of the pixels. Where a max pool holds two
equal values, the gradient goes to one of them: the last in Nx, the first in PyTorch, so the
two can draw a pixel apart there.

`Tycho.Attribution.explainer/2` is the computation, without Kino: it works with
Axon models (dense, convolutional, anything `Nx.Defn.grad` goes through) and
`Tycho.Topology`. Its baseline is zeros unless you give another.

Each step of the path is a gradient of the whole network, so it wants EXLA: for pictures of
32×32 in a network of two convolutions, integrated gradients take 6 ms with it and two minutes
without it, in Nx's own backend, where the plain gradient takes 5 seconds.

## A number

When the model predicts a number, what is explained is the number: how much each input raised
or lowered it, in its own units. The widget sees it (one output without a sigmoid, and a `y`
that is not only 0 and 1), and `task: :regression` or `:classification` decides it.

```elixir
Tycho.Kino.Attribution.new(model, x_test, y: prices, features: names)
Tycho.Attribution.explainer(model, task: :regression).(params, x[[0..0, ..]], [])
```

With several outputs, `output: 2` in the explainer takes the third one.

## A user and a movie

An id has no gradient and no mean: between user 12 and user 14 there is no average user. Taken
out, it is replaced by that of other rows, one at a time, and the prediction averaged over
them. In a network trained on the MovieLens ratings, "Down Periscope" is predicted 2.64 for
one user. With other movies in its place the prediction is 1.07 higher, and with other users
0.05 lower: the movie decides it, and the user hardly counts.

With ids in `x` and `features:`, the widget does this with 64 rows. For anything else,
`baseline: :rows` asks for it, and in `Tycho.Attribution` `baseline:` takes the rows
themselves with `method: :occlusion`.

## When the parts do not add up

Integrated gradients should add up to how far the prediction is from that of the baseline, and
the widget says in red when they are more than 10% off. More `steps:` may fix it: in small
convolutional networks trained on CIFAR-10 and DermaMNIST, 32 steps were more than 10% off in
one explanation in twenty, mostly where the score hardly changed, and 64 to 512 steps brought
each within 5%. The bars themselves had moved little, by at most 6% of the largest. In a
network with an LSTM or a GRU and Nx before 1.0, only the last step gets any weight, and the
training has the same problem:
[see why](something_broken.md#lstm-and-gru-that-learn-from-the-last-step-alone).

## One training at a time

The widget follows one training: another that trains at the same time is left out, and it says
which (`run:` picks the one to follow). A training that goes on from a checkpoint keeps the
epochs before it, and a new one starts over. When the events carry no weights, or weights of
another model, it says so instead of waiting. What cannot be explained says why, and at which
epoch: an example with a NaN in it, or weights that are no longer numbers.

## Which words

The words of a text are ids looked up in an embedding, and there is no gradient by an id.
What can be asked is what the model would say without each of them. For a model with an
embedding that is what the widget does, and `text:` says what each row says:

```elixir
Tycho.Kino.Attribution.new(model, x_test, y: y_test, classes: ["negative", "positive"],
  text: sentences
)
```

![A sentence with each word colored by how much it pushed the prediction](images/words.png)

A positive review of SST-2 that an average of word embeddings calls negative. "rare" and
"honest" spoke for it, and "does n't feel like one", a compliment here, was read word by
word: without "n't" alone the answer is right.

* The weight of a word is how much the log-odds of the class fall without it: 0.65 for
  "n't" makes the odds of "negative" almost twice as large (e to the 0.65). Over a word,
  the probability without it.
* The id of the padding takes its place: the one that fills the short rows of `x`, which the
  widget finds with `text:`, or 0. `baseline:` gives another, such as the id of `[MASK]`.
* `text:` is a list with a string per row, cut at its spaces, or with the tokens, when the
  tokenizer cuts the text otherwise (`Tycho.Attention.tokens/2` has those of Bumblebee). When
  they do not match the ids one by one, the widget says so and shows the positions.
* One word is taken out at a time. Two that say the same cover for each other, and each seems
  to weigh little.
* Words the vocabulary does not have share an id, and so weigh the same.

A model that takes more than the ids goes in a function:

```elixir
predict = fn params, ids ->
  Axon.predict(model, params, %{
    "input_ids" => ids,
    "attention_mask" => Nx.not_equal(ids, 0)
  })
end

Tycho.Kino.Attribution.new(predict, ids, text: tokens)
```

`method: :occlusion` in `Tycho.Attribution.explainer/2` is the computation, and it works for
any input, not only words: in a table, each feature is replaced by its mean, and the widget
offers it as "One at a time".

## Where a transformer looked

```elixir
# Weights you already have, e.g. from Bumblebee
inputs = Bumblebee.apply_tokenizer(tokenizer, ["the cat sat on the mat", "hello"])
outputs = Axon.predict(model, params, inputs, global_layer_options: [output_attentions: true])
Tycho.Kino.Attention.new(outputs, tokens: Tycho.Attention.tokens(tokenizer, inputs))

# Live, while training: a model whose output is its attention weights
attention_model = Axon.container({attention_1, attention_2})
Tycho.Kino.Attention.new(attention_model, x_sample, tokens: token_lists)
```

![Attention maps per layer and head of a network that reverses sequences](images/attention.png)

A grid with one small map per head, one row per layer, plus the mean of each layer's
heads and the *rollout* through the layers. Rows of a map are the queries (the position
that is looking), columns the keys (the positions it looks at). Click a map to see it
large, as a matrix with the tokens on its axes or as lines from each token to the ones
it attends to. Each map can be colored against its own maximum or on the absolute
0 to 1 scale. In the live form, an epoch slider shows the patterns forming.

For the live form, build the model whose output is the attention weights from the same
layers as the model you train (`Axon.container/1` of the attention layers), so it uses
the same parameters; a Bumblebee model can be given as it is (`model_info.model`, with
its inputs map). `Tycho.Attention.normalize/2` accepts the usual layouts (one
tensor per layer, with or without a batch axis; Bumblebee's outputs), and
`Tycho.Attention.rollout/1` is the rollout, usable without Kino.

* Maps named by layer (`layer_2`, `layer_10`) are taken in the order of their numbers.
* `tokens:` cuts each example to its real length: the queries, and the keys too when they
  are the same positions. In cross-attention, `keys:` names the keys (a list, or one per
  row), and keys beyond them are cut off.
* Rows add up to 1 when they are the weights after the softmax and nothing is cut off.
  When they do not, such as scores before the softmax or weight left on the padding, the
  note says how far they are. Negative weights are drawn as 0, and the note says so.
* The weights travel in 8 bits: a cell is within 0.2% of its map's largest weight, and the
  tooltips give two decimals. On five small transformers checked against PyTorch (masks,
  causal, cross-attention, 11 layers) and the tiny BERT of Bumblebee checked against
  transformers, no cell was further off.
* Weights that are not numbers are said in words: NaN in the weights you give raises, and in
  the live form the epoch is named where the training diverged.
* The live form follows one training at a time and says which it leaves out. One that goes
  on from a checkpoint keeps the epochs before it, and a new one starts over. With no
  weights in the epoch events, or weights of another model, it says why the maps are empty.

Attention weights say where a head read from, not why, nor what it did with it: the
values and the layers after it decide that. They are one of the few places a
transformer's working can be read directly, not an explanation of the output.

Notebooks: [`convolutions.livemd`](https://github.com/RicardoSantos-99/tycho/blob/main/notebooks/convolutions.livemd) (attributions on MNIST digits),
[`texts.livemd`](https://github.com/RicardoSantos-99/tycho/blob/main/notebooks/texts.livemd) (which words made a film review look bad) and
[`attention.livemd`](https://github.com/RicardoSantos-99/tycho/blob/main/notebooks/attention.livemd) (a two-layer transformer learning to reverse a sequence).
