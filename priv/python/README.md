# tycho-ml

The Python side of [Tycho](https://hexdocs.pm/tycho), the Elixir library that watches,
diagnoses and steers neural network training in Livebook.

A training in PyTorch (or with Lightning, or the Hugging Face Trainer) sends the events that
Tycho's widgets draw: to a recording that a notebook follows, or, inside Livebook, straight to
Elixir through Pythonx. Pause, Stop and a new learning rate come back to the training.

```bash
pip install tycho-ml
```

Pure Python, 3.9 or later, with no dependencies; the callbacks import Lightning or
`transformers` only when used. The package is imported as `tycho`.

```python
import tycho

run = tycho.Run("mlp", path="runs/mlp.tycho", hyperparams={"lr": 1e-3})
run.start(epochs=5, steps_per_epoch=len(loader), optimizer=optimizer, model=model)
for epoch in range(5):
    for x, y in run.data(loader):        # times the wait for each batch
        loss = train_step(x, y)
        if not run.step(loss=loss):      # False once Stop is pressed
            break
    logits, loss = evaluate(model)
    run.predictions(y_val, logits=logits, inputs=x_val)   # for the confusion matrix and others
    if not run.epoch(validation_loss=loss):   # and so is this
        break
run.done()
```

Which learning rate to start with, before any of it (the model and the optimizer are put back as
they were):

```python
print(tycho.find_lr(model, optimizer, lambda b: loss_fn(model(b[0]), b[1]), loader))
# Suggested learning rate: 8.9e-03, a tenth of the rate of the lowest loss. ...
```

Then, with [Elixir](https://elixir-lang.org/install.html) installed, from a shell:

```bash
tycho watch runs                 # follow the training in the browser, with Pause and Stop
tycho report runs/mlp.tycho      # its report, in one HTML file
tycho diagnose runs/mlp.tycho    # what was found in it, as text
```

In a notebook, `Tycho.Remote.tail("runs/mlp.tycho")` follows the recording as it grows, and
the widgets draw it: the curves, where the time goes (waiting for data, the steps, the rest),
the gradient of each layer, the alerts (gradients that vanish or explode, a NaN, overfitting,
a classifier that always gives the same class), and what the model gets wrong: the confusion
matrix, the calibration, the threshold, the groups of rows it fails on, the labels that look
wrong, the rows an autoencoder copies badly. `tycho.lightning.TychoCallback` and `tycho.hf.TychoCallback` do the same for Lightning
and the Hugging Face Trainer.

The guide, with breakpoints, what-if experiments and loss spikes from Python:
[Can I watch a PyTorch training here?](https://hexdocs.pm/tycho/from_python.html)

Apache-2.0.
