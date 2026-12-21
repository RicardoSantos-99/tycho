# How is it learning?

The curves say *that* the loss goes down. These widgets show *how*: where the weights
go, what kind of minimum they end in, and what the layers do to the data.

## The loss landscape

```elixir
Tycho.Kino.Landscape.new(model, x, y, loss: :binary_cross_entropy)
```

![SGD, momentum and Adam on the same plane of the loss, from the same start to different valleys](images/landscape.png)

Then train one or more runs, each with its own `run:`. A network has thousands of
weights, so its loss is a surface in thousands of dimensions. The widget takes a plane
through the weight space, the two directions along which the weights moved the most
(PCA of every epoch of every run), evaluates the loss over a grid on that plane and
draws each run's path on it, in 2D with contour lines or in 3D (Li et al., 2018).

Runs share the plane, so they can be compared: start them from the same initial weights
(pass the same `Axon.ModelState` to each run) and see SGD crawl down a valley that Adam
crosses, or two optimizers end in different minima. `plane: :random` uses random
directions scaled to the weights instead, to compare the shape of minima between
networks: a narrow valley is a sharp minimum, a wide one a flat minimum.

Each run is one path, by its name: the same name trained again starts a new path, and a
training resumed from an epoch continues it. Two trainings with the same name at the
same time are not mixed: the second is left out, and a line under the title says so.
Epochs count from 1.

Each grid point is a forward pass over `:samples` rows (256 by default here), so the
surface is computed in the background when a run ends. With EXLA it is much faster;
lower `:resolution` or `:samples` for large models. The widget keeps the weights of at
least 20 epochs per run (fewer tilt the plane), so for a large model that is 20 copies
of its weights. `Tycho.Landscape.compute/2` does the same without Kino.

## Sharp or flat minimum

```elixir
Tycho.Kino.Sharpness.new(model, x, y, loss: :categorical_cross_entropy)
```

![The loss around two minima: the one of the large batch climbs sooner](images/sharpness.png)

When each run ends, the widget pushes its final weights in random directions at growing
distances and plots the loss against the distance: one curve per run, with a band for
the spread over the directions. A curve that stays low further out is a flatter
minimum; *reach* is how far the weights can move before the loss rises by 0.1. The 3D
view draws each direction as a spoke around the minimum: a narrow funnel or a wide
bowl. The directions are filter-normalized and the same for every run, so runs of the
same network compare, such as a large batch against a small one. Each run is measured
from its own last weights (so it needs every layer's weights in its epoch events), and
epochs count from 1. `Tycho.Sharpness.profile/2` does the same without Kino.

## What each layer does with the data

```elixir
Tycho.Kino.Embeddings.new(model, x, y, classes: ["arm 1", "arm 2", "arm 3"])
```

![Three spirals as the second hidden layer sees them, separable by a straight cut](images/embeddings.png)

The activations of a sample of inputs at each layer, projected to 2D or 3D with PCA,
colored by class, epoch by epoch. At the start the classes are mixed in every layer; as
the network learns, each layer pulls them further apart, the later ones more. Under the
chart, the accuracy of a linear classifier on that layer, epoch by epoch: how close the
layer is to separating the classes with a straight cut, which is all the layers after
it need. Each point is judged by the classifier fitted without it, so a wide layer of
noise shows chance, not the points it could memorize. Each frame is turned to match the
previous one, so the points move instead of flipping. Of more than 500 rows it draws 500,
evenly spaced (`samples:`), and leaves out those with a NaN; it says both.

PCA keeps the large distances and can flatten clusters into each other. With
`projections: [:tsne, :umap]`, buttons switch to t-SNE or UMAP (`Tycho.Manifold`),
which keep the neighborhoods instead: on MNIST's last hidden layer they show each digit
as a group of its own where PCA mixes most of them. The first layout of a layer takes a
few seconds (t-SNE more than UMAP), and those of the next epochs, each starting from the
previous one, about one or less. They are computed apart from the training, which does not
wait for them: a fast one leaves epochs without a layout. They are drawn in 2D only.

Works with any Axon model, convolutional ones included (`layers:` picks which layers to
offer). When the inputs are images, hovering a point shows its picture.

Notebooks: [`loss_landscape.livemd`](https://github.com/RicardoSantos-99/tycho/blob/main/notebooks/loss_landscape.livemd) (SGD, momentum and Adam from the same start),
[`sharp_minima.livemd`](https://github.com/RicardoSantos-99/tycho/blob/main/notebooks/sharp_minima.livemd) (a batch of 32 against a batch of 2000 on MNIST),
[`hidden_layers.livemd`](https://github.com/RicardoSantos-99/tycho/blob/main/notebooks/hidden_layers.livemd) (three spirals untangled layer by layer), [`convolutions.livemd`](https://github.com/RicardoSantos-99/tycho/blob/main/notebooks/convolutions.livemd)
(t-SNE and UMAP of a CNN's layers).
