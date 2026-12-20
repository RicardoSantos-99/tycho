# Inside a convolutional network

```elixir
Tycho.Kino.Conv.new(model, x_test, y: y_test, classes: Enum.map(0..9, &to_string/1))
```

![The filters of two convolutions and what each channel sees in a digit](images/conv.png)

**Filters.** One small picture per filter of every convolution (Axon's kernels are
`{height, width, in, out}`, or `{out, in, height, width}` with `channels: :first`, which
is read as well): blue where the filter wants bright input, red where it wants dark. In
the first layer the input channels are the image's, so a filter reads as the pattern it
responds to: an edge, a stroke, a blob. In deeper layers each filter has one small square
per input channel: how much it weighs each map of the layer before. In a grouped or
depthwise convolution a filter sees only the channels of its group, and the larger view
numbers them. A slider goes back through the epochs, and *change since start* shows only
what training added to the random initial filters. It is computed from the weights
themselves: with a small learning rate the change is far below a step of the colors of
the weights, and it still shows, with the right sign. Click a filter to see it larger,
with the size of its weights and its distance from the start over the epochs, both
counted over all of its weights, also the channels not drawn.

**Feature maps.** Pick one of a few examples of `x` (`examples:`, 12 by default): each
spatial layer shows one map per channel, dark blue where that channel's filter found its
pattern, at the epoch of the slider, with the network's prediction for the example.
A convolution followed by an activation is shown after the activation. Clicking a filter
outlines the maps it makes, and clicking a map, its filter. An example with a NaN or an
infinite has no maps, and says so; a prediction that is no longer numbers says from
which epoch. `Tycho.Conv` is the computation, usable without Kino.

**One training.** The widget follows one training at a time: another that trains
meanwhile is left out, with a line that says so, and `run:` picks which. A training
resumed from a checkpoint keeps the epochs it had until there. When the events carry no
weights, or weights of another model, it says why there is nothing to draw. It keeps the
weights of each epoch for the slider and the maps, as many epochs as fit in about 4
million numbers, at least 3 (`keep:` sets how many).

The widget draws 2D convolutions; a model with only 1D or 3D ones is refused with a
message. The examples are drawn as pictures when the input has 1 or 3 channels; with 2,
`image: false` shows them by number.

## Images in the other widgets

`Tycho.Image` turns the examples of `x` into small pictures for the browser, with no
dependency. The layout is read from the shape: `{n, h, w}` (grayscale), `{n, h, w, c}`
(channels last, as Axon uses) or `{n, c, h, w}` (channels first, as `Scidata.MNIST`
gives), with `c` 1 or 3. For flat rows, give it: `image: {28, 28}`. With images,
`Tycho.Kino.Examples` shows each example's picture, `Tycho.Kino.Confusion` a
gallery per cell and `Tycho.Kino.Embeddings` the picture of the point under the
mouse. `image: false` turns them off.

## Use EXLA

Convolutions are slow on Nx's default backend, which is plain Elixir: a small CNN on a
few thousand MNIST digits takes seconds per epoch with EXLA and minutes without.

```elixir
Mix.install([
  {:tycho, "~> 0.3"},
  {:axon, "~> 0.8.0"},
  {:exla, ">= 0.0.0"},
  {:fine, "~> 0.1.0", override: true},
  {:scidata, "~> 0.1"},
  {:kino_vega_lite, "~> 0.1"}
])

Nx.global_default_backend(EXLA.Backend)
Nx.Defn.global_default_options(compiler: EXLA)
```

and `compiler: EXLA` in `Axon.Loop.run/4`. EXLA 0.13 does not compile with `fine` 0.2,
hence the pin.

Notebook: [`convolutions.livemd`](https://github.com/RicardoSantos-99/tycho/blob/main/notebooks/convolutions.livemd) (a small CNN on MNIST, with every widget).
