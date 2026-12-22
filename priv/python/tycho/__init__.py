"""Tycho for trainings written in Python.

A training in PyTorch (or with Lightning, or the Hugging Face Trainer) sends the events
that Tycho's widgets draw: to a recording that a notebook follows
(`Tycho.Remote.tail/2`), or, inside Livebook, straight to Elixir through Pythonx
(`Tycho.Python.listen/1`). Pause, Stop and a new learning rate come back.

    import tycho

    run = tycho.Run("mlp", path="runs/mlp.tycho", hyperparams={"lr": 1e-3})
    run.start(epochs=5, steps_per_epoch=len(loader), optimizer=optimizer, model=model)
    for epoch in range(5):
        for x, y in run.data(loader):
            ...
            run.step(loss=loss)
        if not run.epoch(validation_loss=val_loss):   # False once Stop is pressed
            break
    run.done()

`model=` has every epoch say what each layer got (the norm of its gradient, how much its
weights changed), and `run.data` tells the time waiting for batches from that of the steps.

`tycho.find_lr` tells which learning rate to start with.

`tycho.lightning.TychoCallback` and `tycho.hf.TychoCallback` do the same
for Lightning and the Hugging Face Trainer.
"""

from .etf import Atom
from .lr import LRRange, find_lr
from .run import Run, metric_name
from .state import State, seed_all

__all__ = ["Run", "State", "Atom", "LRRange", "find_lr", "metric_name", "seed_all"]
__version__ = "0.4.0"
