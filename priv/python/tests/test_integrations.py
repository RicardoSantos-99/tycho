"""The callbacks for Lightning and the Hugging Face Trainer, with the real libraries
(skipped where they are not installed)."""

import os
import sys

# The package next to this folder, from wherever the tests are run.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import array
import importlib.util
import tempfile
import time
import unittest
import warnings

from tycho import Atom
from tycho.etf import decode, frame, read_frames

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_LIGHTNING = HAS_TORCH and (
    importlib.util.find_spec("lightning") is not None
    or importlib.util.find_spec("pytorch_lightning") is not None
)
HAS_HF = HAS_TORCH and all(
    importlib.util.find_spec(m) is not None for m in ("transformers", "accelerate")
)


def events(path, kind=None):
    frames, _ = read_frames(path, 0)
    evs = [decode(f) for f in frames][1:]
    return [(m, meta) for (_, m, meta) in evs if kind is None or meta["type"] == kind]


def data(n=64):
    import torch

    g = torch.Generator().manual_seed(0)
    x = torch.randn(n, 4, generator=g)
    return x, x.sum(1, keepdim=True)


@unittest.skipUnless(HAS_LIGHTNING, "Lightning is not installed")
class LightningTest(unittest.TestCase):
    def test_callback(self):
        import torch

        try:
            import lightning as L
        except ImportError:
            import pytorch_lightning as L
        from tycho.lightning import TychoCallback

        class Model(L.LightningModule):
            def __init__(self, lr=0.05):
                super().__init__()
                self.save_hyperparameters()
                self.net = torch.nn.Linear(4, 1)

            def training_step(self, batch, _):
                x, y = batch
                loss = torch.nn.functional.mse_loss(self.net(x), y)
                self.log("train_loss", loss, on_step=True, on_epoch=True)
                return loss

            def validation_step(self, batch, _):
                x, y = batch
                self.log("val_loss", torch.nn.functional.mse_loss(self.net(x), y))

            def configure_optimizers(self):
                return torch.optim.SGD(self.parameters(), lr=self.hparams.lr)

        class StopAfterFirstEpoch(L.Callback):
            def __init__(self, path):
                self.path = path

            def on_train_epoch_end(self, trainer, module):
                if trainer.current_epoch == 0:
                    with open(self.path + ".control", "ab") as f:
                        f.write(frame((Atom("tycho_control"), "pl", Atom("stop"))))
                    time.sleep(0.3)

        x, y = data()
        loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x, y), batch_size=8)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "pl.tycho")
            trainer = L.Trainer(
                max_epochs=5, logger=False, enable_checkpointing=False,
                enable_progress_bar=False, enable_model_summary=False,
                callbacks=[TychoCallback("pl", path=path, every=2, git=False),
                           StopAfterFirstEpoch(path)],
            )
            trainer.fit(Model(), loader, loader)

            (_, start), = events(path, "start")
            self.assertEqual((start["epochs"], start["iterations"]), (5, 8))
            self.assertEqual(start["learning_rate"], 0.05)
            self.assertEqual(start["hyperparams"]["lr"], 0.05)
            self.assertTrue(events(path, "step"))
            epochs = events(path, "epoch")
            self.assertEqual([meta["epoch"] for _, meta in epochs], [0, 1])
            m = epochs[0][0]
            self.assertIn("validation_loss", m)
            self.assertIn("loss", m)
            self.assertNotIn("loss_step", m)
            (_, done), = events(path, "done")
            self.assertEqual(done["status"], "halted")


    def test_time_layers_and_labels(self):
        import torch

        try:
            import lightning as L
        except ImportError:
            import pytorch_lightning as L
        from tycho.lightning import TychoCallback

        class Slow(torch.utils.data.Dataset):
            def __init__(self, x, y):
                self.x, self.y = x, y

            def __len__(self):
                return len(self.x)

            def __getitem__(self, i):
                time.sleep(0.001)
                return self.x[i], self.y[i]

        class Model(L.LightningModule):
            def __init__(self):
                super().__init__()
                self.net = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.ReLU(),
                                               torch.nn.Linear(8, 2))
                self.taken = []

            def forward(self, x):
                return self.net(x)

            def training_step(self, batch, _):
                x, y = batch
                return torch.nn.functional.cross_entropy(self(x), y)

            def optimizer_step(self, *args, **kwargs):
                super().optimizer_step(*args, **kwargs)
                self.taken.append(float(self.net[0].weight.grad.norm()))

            def validation_step(self, batch, _):
                time.sleep(0.01)
                x, y = batch
                self.log("val_acc", (self(x).argmax(1) == y).float().mean())

            def configure_optimizers(self):
                return torch.optim.SGD(self.parameters(), lr=0.05)

        x, _ = data(64)
        y = (x[:, 0] > 0.9).long()
        load = torch.utils.data.DataLoader
        torch.manual_seed(0)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "lm.tycho")
            model = Model()
            trainer = L.Trainer(
                max_epochs=2, logger=False, enable_checkpointing=False, accelerator="cpu",
                enable_progress_bar=False, enable_model_summary=False, gradient_clip_val=0.1,
                callbacks=[TychoCallback("lm", path=path, every=1, git=False)],
            )
            trainer.fit(model, load(Slow(x, y), batch_size=16),
                        load(torch.utils.data.TensorDataset(x, y), batch_size=16))
            (_, first), (_, second) = events(path, "epoch")
        share = 1 - float(y.float().mean())
        self.assertEqual(first["baseline"], {"rows": 64, "accuracy": share})
        t = second["timing"]
        self.assertEqual(t["steps"], 4)
        self.assertGreater(t["data"], 0.05)
        self.assertLess(t["compute"], t["data"])
        self.assertGreater(t["validation"], 0.035)
        self.assertLess(t["validation"], 0.2)
        self.assertEqual([la["name"] for la in first["layers"]],
                         ["net.0 (Linear)", "net.2 (Linear)"])
        # As the optimizer took them, clipped, at every step of the first epoch.
        rms = (sum(n * n for n in model.taken[:4]) / 4) ** 0.5
        self.assertAlmostEqual(first["layers"][0]["gradient"], rms, places=5)
        self.assertLessEqual(rms, 0.1001)
        self.assertGreater(first["layers"][0]["update"], 0)

    def test_predictions(self):
        import torch

        try:
            import lightning as L
        except ImportError:
            import pytorch_lightning as L
        from tycho.lightning import TychoCallback

        class Model(L.LightningModule):
            def __init__(self, returns, out):
                super().__init__()
                self.net, self.returns = torch.nn.Linear(4, out), returns

            def training_step(self, batch, _):
                return self.net(batch[0]).pow(2).mean()

            def validation_step(self, batch, _):
                return self.returns(self.net(batch[0]), batch[1])

            def configure_optimizers(self):
                return torch.optim.SGD(self.parameters(), lr=0.05)

        x, numbers = data(64)
        y = (x[:, 0] > 0.9).long()
        load = torch.utils.data.DataLoader

        def fit(returns, y, out, **options):
            with tempfile.TemporaryDirectory() as d:
                path, model = os.path.join(d, "lm.tycho"), Model(returns, out)
                rows = torch.utils.data.TensorDataset(x, y)
                L.Trainer(
                    max_epochs=2, logger=False, enable_checkpointing=False, accelerator="cpu",
                    enable_progress_bar=False, enable_model_summary=False,
                    callbacks=[TychoCallback("lm", path=path, git=False, **options)],
                ).fit(model, load(rows, batch_size=16), load(rows, batch_size=20))
                sent = [meta["predictions"] for _, meta in events(path, "predictions")]
                return sent, events(path, "epoch"), model.net(x).detach()

        # The rows of the check before the training are not among them.
        sent, epochs, logits = fit(lambda out, _: {"logits": out}, y, 2)
        self.assertEqual([p["shape"] for p in sent], [[64, 2]] * 2)
        said = array.array("f", sent[1]["outputs"])
        for a, b in zip(said, logits.softmax(1).flatten().tolist()):
            self.assertAlmostEqual(a, b, 5)
        right = float((logits.argmax(1) == y).float().mean())
        self.assertAlmostEqual(epochs[1][0]["validation_accuracy"], right, 6)
        self.assertFalse({"inputs", "classes"} & (set(sent[0]) | set(sent[1])))

        # The rows only when asked for, once, and what validation_step gives itself.
        logits = lambda out, _: {"logits": out}  # noqa: E731
        sent, _, _ = fit(logits, y, 2, inputs=True, classes=["low", "high"], features=list("abcd"))
        self.assertEqual(sent[0]["inputs"]["shape"], [64, 4])
        self.assertEqual(sent[0]["inputs"]["data"], x.numpy().astype("<f4").tobytes())
        self.assertEqual((sent[0]["classes"], sent[0]["features"]), (["low", "high"], list("abcd")))
        self.assertNotIn("inputs", sent[1])
        sent, _, _ = fit(lambda out, _: {"logits": out, "inputs": ["one"] * len(out)}, y, 2)
        self.assertEqual(sent[0]["texts"], ["one"] * 64)
        with self.assertRaisesRegex(ValueError, "inputs: True"):
            TychoCallback("lm", inputs=x)

        sent, _, out = fit(lambda out, y: {"preds": out, "targets": y}, numbers, 1)
        self.assertEqual((sent[1]["task"], sent[1]["rows"]), ("regression", 64))
        self.assertAlmostEqual(array.array("f", sent[1]["outputs"])[5], float(out[5]), 5)

        # Several labels a row: the probability of each on its own.
        many = torch.stack([y, x[:, 1] > 0, x[:, 2] > 1], 1).float()
        sent, epochs, logits = fit(lambda out, _: {"logits": out}, many, 3, classes=list("abc"))
        self.assertEqual((sent[1]["task"], sent[1]["shape"]), ("labels", [64, 3]))
        self.assertEqual(sent[0]["classes"], ["a", "b", "c"])
        self.assertEqual(list(map(ord, sent[1]["y"])), many.int().flatten().tolist())
        for a, b in zip(array.array("f", sent[1]["outputs"]), logits.sigmoid().flatten().tolist()):
            self.assertAlmostEqual(a, b, 5)
        said = logits >= 0
        f1 = 2 * float((said * many).sum()) / float(said.sum() + many.sum())
        self.assertAlmostEqual(epochs[1][0]["validation_f1"], f1, 6)
        self.assertNotIn("validation_accuracy", epochs[1][0])

        # An answer for each token, when it is returned with its labels: of all the batches.
        def tokens(out, _):
            out = out.reshape(-1, 3, 2)
            return {"logits": out, "labels": torch.arange(out.shape[0] * 3).reshape(-1, 3) % 2}

        sent, epochs, logits = fit(tokens, y, 6, classes=["low", "high"])
        self.assertEqual([p["shape"] for p in sent], [[192, 2]] * 2)
        self.assertEqual(sent[0]["classes"], ["low", "high"])
        said = array.array("f", sent[1]["outputs"])
        for a, b in zip(said, logits.reshape(-1, 2).softmax(1).flatten().tolist()):
            self.assertAlmostEqual(a, b, 5)
        self.assertEqual(epochs[0][1]["baseline"], {"rows": 192, "accuracy": 0.5, "positions": True})
        self.assertIn("validation_accuracy", epochs[1][0])
        self.assertEqual(fit(lambda out, _: {"logits": out.reshape(-1, 3, 2)}, y, 6)[0], [])

        # The classes predicted, something else, or nothing: there is nothing to send.
        for returns in (lambda out, _: {"preds": out.argmax(1)}, lambda out, _: None,
                        lambda out, _: {"logits": out[:, :, None]}, lambda out, _: out.sum()):
            self.assertEqual(fit(returns, y, 2)[0], [])
        # And what breaks it does not stop the fit.
        with self.assertWarnsRegex(RuntimeWarning, "are not sent: probs"):
            sent, epochs, _ = fit(lambda out, _: {"probs": out * 100}, y, 2)
        self.assertEqual((sent, len(epochs)), ([], 2))

    def test_what_if(self):
        # Asked as Tycho.WhatIf.ask/3 sends it: each branch a Trainer of its own,
        # resumed from a checkpoint of the fit, which goes on as it was.
        import torch

        try:
            import lightning as L
        except ImportError:
            import pytorch_lightning as L
        from tycho.lightning import TychoCallback

        class Model(L.LightningModule):
            def __init__(self):
                super().__init__()
                self.net = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.Tanh(),
                                               torch.nn.Dropout(0.2), torch.nn.Linear(8, 1))

            def forward(self, x):
                return self.net(x)

            def training_step(self, batch, _):
                x, y = batch
                return torch.nn.functional.mse_loss(self(x), y)

            def validation_step(self, batch, _):
                x, y = batch
                self.log("val_loss", torch.nn.functional.mse_loss(self(x), y))

            def configure_optimizers(self):
                opt = torch.optim.SGD(self.parameters(), lr=0.05, momentum=0.9)
                return {"optimizer": opt,
                        "lr_scheduler": torch.optim.lr_scheduler.StepLR(opt, 1, 0.5)}

        def ask(path, ref, change, **more):
            request = {Atom("ref"): ref, Atom("at"): 1,
                       Atom("change"): {Atom(k): v for k, v in change.items()}}
            request.update({Atom(k): v for k, v in more.items()})
            with open(path + ".control", "ab") as f:
                f.write(frame((Atom("tycho_control"), "pl",
                               (Atom("change"), ref.encode(), (Atom("what_if"), request)))))

        class Ask(L.Callback):
            def __init__(self, path, callback):
                self.path, self.callback = path, callback

            def on_train_epoch_start(self, trainer, module):
                if trainer.current_epoch == 1:
                    # The learning rate of the epoch after (the scheduler has stepped:
                    # halved twice): the same in a treatment and its placebo.
                    ask(self.path, "same", {"learning_rate": 0.0125}, id=1, seeds=[1, 2],
                        epochs=1)
                    ask(self.path, "lower", {"learning_rate": 0.0025}, id=2, seeds=[3, 4],
                        epochs=2)
                    self.callback.run._poll(force=True)

        def fit(path, asked):
            torch.manual_seed(0)
            x, y = data()
            train = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x, y),
                                                batch_size=8, shuffle=True)
            val = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x, y), batch_size=32)
            model = Model()
            callback = TychoCallback("pl", path=path, git=False)
            trainer = L.Trainer(
                max_epochs=3, accelerator="cpu", logger=False, enable_checkpointing=False,
                enable_progress_bar=False, enable_model_summary=False,
                callbacks=[callback] + ([Ask(path, callback)] if asked else []),
            )
            trainer.fit(model, train, val)
            return model

        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "pl.tycho")
            asked = fit(path, True)
            plain = fit(os.path.join(d, "plain.tycho"), False)
            evs = [meta for _, meta in events(path)]
            (start,) = [m for m in evs if m["type"] == "start" and m["run"] == "pl"]
            self.assertTrue(start["branchable"])

            # The fit went on as if the experiments had not happened.
            for a, b in zip(asked.parameters(), plain.parameters()):
                self.assertTrue(torch.equal(a, b))
            ours = [m for m, meta in events(path, "epoch") if meta["run"] == "pl"]
            alone = [m for m, _ in events(os.path.join(d, "plain.tycho"), "epoch")]
            self.assertEqual(ours, alone)

            branches = {}
            for m, meta in events(path):
                if meta["run"] != "pl":
                    branches.setdefault(meta["run"], []).append((m, meta))
            self.assertEqual(len(branches), 8)
            for name, evs in branches.items():
                (_, start), = [(m, meta) for m, meta in evs if meta["type"] == "start"]
                w = start["forked_from"]["what_if"]
                self.assertEqual(start["forked_from"]["epoch"], 1)
                epochs = [meta["epoch"] for _, meta in evs if meta["type"] == "epoch"]
                self.assertEqual(epochs, [2] if w["experiment"] == 1 else [2, 3])
                lr = 0.0025 if w["experiment"] == 2 and w["role"] == "treatment" else 0.0125
                self.assertAlmostEqual(start["learning_rate"], lr)
                self.assertEqual([meta["status"] for _, meta in evs if meta["type"] == "done"],
                                 ["completed"])

            def last(experiment, role, seed):
                for name, evs in branches.items():
                    (_, start), = [(m, meta) for m, meta in evs if meta["type"] == "start"]
                    w = start["forked_from"]["what_if"]
                    if (w["experiment"], w["role"], w["seed"]) == (experiment, role, seed):
                        return [m for m, meta in evs if meta["type"] == "epoch"][-1]

            # The same batches, in the same order, and the same dropout: a change that
            # changes nothing is its placebo.
            for seed in (1, 2):
                self.assertEqual(last(1, "treatment", seed), last(1, "placebo", seed))
            self.assertNotEqual(last(1, "placebo", 1), last(1, "placebo", 2))
            self.assertNotEqual(last(2, "treatment", 3), last(2, "placebo", 3))


    def test_flight(self):
        # The loss of each batch (not divided by the batches accumulated), and a spike
        # taken apart with the weights its step started from.
        import torch
        import torch.nn.functional as F

        try:
            import lightning as L
        except ImportError:
            import pytorch_lightning as L
        from tycho.lightning import TychoCallback

        class Model(L.LightningModule):
            def __init__(self):
                super().__init__()
                self.net = torch.nn.Linear(4, 1)
                self.losses = []

            def forward(self, x):
                return self.net(x)

            def training_step(self, batch, _):
                x, y, _ = batch
                loss = F.mse_loss(self(x), y)
                self.losses.append(loss.item())
                return loss

            def configure_optimizers(self):
                return torch.optim.SGD(self.parameters(), lr=0.01)

        torch.manual_seed(0)
        x, y = data(256)
        y[203] = 60.0  # a typo, in the 26th batch
        loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(x, y, torch.arange(256)), batch_size=8)
        model = Model()
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "pl.tycho")
            callback = TychoCallback("pl", path=path, every=1, git=False,
                                        flight={"loss": F.mse_loss, "window": 20})
            trainer = L.Trainer(
                max_epochs=1, accelerator="cpu", accumulate_grad_batches=2, logger=False,
                enable_checkpointing=False, enable_progress_bar=False,
                enable_model_summary=False, callbacks=[callback],
            )
            trainer.fit(model, loader)

            steps = [m["loss"] for m, _ in events(path, "step")]
            self.assertEqual(len(steps), 32)
            for a, b in zip(steps, model.losses):
                self.assertAlmostEqual(a, b, places=4)
            (m, spike), = events(path, "spike")
            self.assertEqual((spike["step"], spike["flight"]["index"]), (26, 25))
            explained = spike["flight"]["explained"]
            self.assertEqual(explained["n"], 8)
            top = max(explained["examples"], key=lambda e: e["share"])
            self.assertEqual(top["index"], 203)
            # Before the step: the examples' losses are those of the batch's own loss.
            losses = [e["loss"] for e in explained["examples"]]
            self.assertAlmostEqual(sum(losses) / len(losses), m["loss"], places=3)


@unittest.skipUnless(HAS_HF, "transformers is not installed")
class HuggingFaceTest(unittest.TestCase):
    def test_callback(self):
        import torch
        from transformers import Trainer, TrainerCallback, TrainingArguments

        from tycho.hf import TychoCallback

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.net = torch.nn.Linear(4, 1)

            def forward(self, x, labels=None):
                out = self.net(x)
                loss = torch.nn.functional.mse_loss(out, labels) if labels is not None else None
                return {"loss": loss, "logits": out}

        class HalveAfterFirstEpoch(TrainerCallback):
            def on_epoch_end(self, args, state, control, **kwargs):
                if round(state.epoch) == 1:
                    change = (Atom("change"), b"id", (Atom("learning_rate_by"), 0.5))
                    with open(path + ".control", "ab") as f:
                        f.write(frame((Atom("tycho_control"), "hf", change)))
                    time.sleep(0.3)

        x, y = data()
        rows = [{"x": x[i], "labels": y[i]} for i in range(len(x))]
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "hf.tycho")
            args = TrainingArguments(
                output_dir=d, num_train_epochs=3, per_device_train_batch_size=8,
                learning_rate=0.05, logging_steps=2, eval_strategy="epoch",
                save_strategy="no", report_to=[], use_cpu=True, disable_tqdm=True,
            )
            trainer = Trainer(model=Model(), args=args, train_dataset=rows, eval_dataset=rows,
                              callbacks=[TychoCallback("hf", path=path, git=False),
                                         HalveAfterFirstEpoch()])
            trainer.train()

            (_, start), = events(path, "start")
            self.assertEqual((start["epochs"], start["iterations"]), (3, 8))
            self.assertAlmostEqual(start["learning_rate"], 0.05)
            self.assertEqual(start["hyperparams"]["batch_size"], 8)
            steps = events(path, "step")
            self.assertEqual(len(steps), 12)
            self.assertTrue(all("loss" in m for m, _ in steps))
            epochs = events(path, "epoch")
            self.assertEqual([meta["epoch"] for _, meta in epochs], [0, 1, 2])
            self.assertTrue(all("validation_loss" in m and "loss" in m for m, _ in epochs))
            (_, done), = events(path, "done")
            self.assertEqual((done["status"], done["step"]), ("completed", 24))

            # Halved after the first epoch: the linear schedule goes on from half.
            (_, change), = events(path, "change")
            self.assertAlmostEqual(change["value"], change["previous"] / 2)
            self.assertAlmostEqual(trainer.lr_scheduler.base_lrs[0], 0.025)

    def test_resumed(self):
        import torch
        from transformers import Trainer, TrainingArguments

        from tycho.hf import TychoCallback

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.net = torch.nn.Linear(4, 1)

            def forward(self, x, labels=None):
                out = self.net(x)
                return {"loss": torch.nn.functional.mse_loss(out, labels), "logits": out}

        x, y = data()  # 8 steps an epoch
        rows = [{"x": x[i], "labels": y[i]} for i in range(len(x))]
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "hf.tycho")

            def train(resume=None, stop=None, **options):
                class Cut(TychoCallback):
                    def on_step_end(self, args, state, control, **kwargs):
                        super().on_step_end(args, state, control, **kwargs)
                        if state.global_step == stop:
                            raise KeyboardInterrupt

                args = TrainingArguments(
                    output_dir=d, per_device_train_batch_size=8, eval_strategy="epoch",
                    save_steps=4, logging_steps=1, report_to=[], use_cpu=True, disable_tqdm=True, **options)
                trainer = Trainer(model=Model(), args=args, train_dataset=rows, eval_dataset=rows,
                                  callbacks=[Cut("hf", path=path, git=False, every=1)])
                try:
                    trainer.train(resume_from_checkpoint=resume and os.path.join(d, resume))
                except KeyboardInterrupt:
                    pass
                frames = [decode(f) for f in read_frames(path, 0)[0]]
                last = max(i for i, f in enumerate(frames) if f[0] == Atom("tycho_recording"))
                found = frames[last + 1:]
                of = lambda kind: [meta for _, _, meta in found if meta["type"] == kind]
                (start,), steps = of("start"), [meta["step"] for meta in of("step")]
                ends = [meta["epoch"] for meta in of("epoch")]
                return (start["epoch"], start["step"], start["epochs"]), steps, ends

            _, steps, _ = train(stop=6, num_train_epochs=3)
            self.assertEqual(steps, list(range(1, 6)))  # (the loss of the last one was not logged)
            # From the middle of the first epoch, from the end of it, and of the second.
            start, steps, ends = train("checkpoint-4", stop=10, num_train_epochs=3)
            self.assertEqual((start, steps, ends), ((0, 4, 3), list(range(5, 10)), [0]))
            start, steps, ends = train("checkpoint-8", stop=17, num_train_epochs=3)
            self.assertEqual((start, steps, ends), ((1, 8, 3), list(range(9, 17)), [1]))
            # Of a training planned in steps, whose last epoch is not whole.
            start, steps, ends = train("checkpoint-12", max_steps=20)
            self.assertEqual((start, steps[0], ends), ((1, 12, 3), 13, [1, 2]))


    def test_time_layers_and_labels(self):
        import torch
        from transformers import Trainer, TrainingArguments

        from tycho.hf import TychoCallback

        class Rows(torch.utils.data.Dataset):
            def __init__(self, x, y, wait=0.0):
                self.x, self.y, self.wait = x, y, wait

            def __len__(self):
                return len(self.x)

            def __getitem__(self, i):
                time.sleep(self.wait)
                return {"x": self.x[i], "labels": self.y[i]}

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.net = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.ReLU(),
                                               torch.nn.Linear(8, 2))

            def forward(self, x, labels=None):
                out = self.net(x)
                return {"loss": torch.nn.functional.cross_entropy(out, labels), "logits": out}

        def accuracy(prediction):
            return {"accuracy": float((prediction.predictions.argmax(1)
                                       == prediction.label_ids).mean())}

        x, _ = data(64)
        y = (x[:, 0] > 0.9).long()
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "hf.tycho")
            args = TrainingArguments(
                output_dir=d, num_train_epochs=2, per_device_train_batch_size=16,
                eval_strategy="epoch", save_strategy="no", logging_steps=2, report_to=[],
                use_cpu=True, disable_tqdm=True, max_grad_norm=0.1)
            trainer = Trainer(
                model=Model(), args=args, train_dataset=Rows(x, y, 0.003),
                eval_dataset=Rows(x, y), compute_metrics=accuracy,
                callbacks=[TychoCallback("hf", path=path, every=1, git=False)])
            trainer.train()
            self.assertIs(trainer.compute_metrics, accuracy)
            (m, first), (_, second) = events(path, "epoch")
        self.assertIn("validation_accuracy", m)
        share = 1 - float(y.float().mean())
        self.assertEqual(first["baseline"], {"rows": 64, "accuracy": share})
        t = second["timing"]
        self.assertEqual(t["steps"], 4)
        self.assertGreater(t["data"], 0.05)
        self.assertLess(t["compute"], t["data"])
        self.assertGreater(t["validation"], 0)
        self.assertEqual([la["name"] for la in first["layers"]],
                         ["net.0 (Linear)", "net.2 (Linear)"])
        total = sum(la["gradient"] ** 2 for la in first["layers"]) ** 0.5
        self.assertGreater(total, 0)
        self.assertLessEqual(total, 0.1001)

    def test_predictions(self):
        import torch
        from transformers import Trainer, TrainingArguments

        from tycho.hf import TychoCallback

        class Rows(torch.utils.data.Dataset):
            def __init__(self, x, y):
                self.x, self.y = x, y

            def __len__(self):
                return len(self.x)

            def __getitem__(self, i):
                return {"x": self.x[i], "labels": self.y[i], **self.more(i)}

            def more(self, i):
                return {}

        class Texts(Rows):
            def more(self, i):
                return {"text": "row %d" % i}

        class Turned(Rows):  # asked for the second time, by the callback, it gives another row
            def __init__(self, x, y):
                super().__init__(x, y)
                self.times = [0] * len(x)

            def __getitem__(self, i):
                self.times[i] += 1
                return super().__getitem__(63 - i if self.times[i] == 2 else i)

        class Config:
            problem_type, id2label = None, {0: "low", 1: "high"}

            def to_json_string(self):
                return "{}"

        class Model(torch.nn.Module):
            def __init__(self, out):
                super().__init__()
                self.net = torch.nn.Linear(4, out)

            def forward(self, x, labels=None):
                out = self.net(x)
                if labels.is_floating_point() and out.shape[1] > 1:
                    loss = torch.nn.functional.binary_cross_entropy_with_logits(out, labels)
                else:
                    loss = (torch.nn.functional.cross_entropy(out, labels) if out.shape[1] > 1
                            else torch.nn.functional.mse_loss(out, labels))
                return {"loss": loss, "logits": out}

        x, numbers = data(64)

        def train(y, out, config=None, of=Rows, **options):
            with tempfile.TemporaryDirectory() as d:
                path, model = os.path.join(d, "hf.tycho"), Model(out)
                if config is not None:
                    model.config = config
                args = TrainingArguments(
                    output_dir=d, num_train_epochs=2, per_device_train_batch_size=16,
                    eval_strategy="epoch", save_strategy="no", report_to=[], use_cpu=True,
                    disable_tqdm=True)
                trainer = Trainer(
                    model=model, args=args, train_dataset=Rows(x, y), eval_dataset=of(x, y),
                    data_collator=lambda items: {k: torch.stack([i[k] for i in items])
                                                 for k in ("x", "labels")},
                    compute_metrics=lambda p: {"rows": len(p.label_ids)},
                    callbacks=[TychoCallback("hf", path=path, git=False, **options)])
                trainer.train()
                with warnings.catch_warnings():
                    warnings.simplefilter("error")
                    trainer.evaluate()  # after the training: not of any epoch of it
                sent = [meta["predictions"] for _, meta in events(path, "predictions")]
                return sent, events(path, "epoch"), model.net(x).detach()

        y = (x[:, 0] > 0.9).long()
        sent, epochs, logits = train(y, 2, Config())
        self.assertEqual([p["shape"] for p in sent], [[64, 2]] * 2)
        self.assertEqual(sent[0]["classes"], ["low", "high"])
        self.assertNotIn("inputs", sent[0])
        for a, b in zip(array.array("f", sent[1]["outputs"]), logits.softmax(1).flatten().tolist()):
            self.assertAlmostEqual(a, b, 5)
        right = float((logits.argmax(1) == y).float().mean())
        self.assertAlmostEqual(epochs[1][0]["validation_accuracy"], right, 6)

        # The rows of the dataset, when asked for, once; not when the labels say it is another.
        sent, _, _ = train(y, 2, inputs=True)
        self.assertEqual(sent[0]["inputs"]["data"], x.numpy().astype("<f4").tobytes())
        self.assertNotIn("inputs", sent[1])
        sent, _, _ = train(y, 2, of=Texts, inputs=True)
        self.assertEqual(sent[0]["texts"], ["row %d" % i for i in range(64)])
        with self.assertWarnsRegex(RuntimeWarning, "in another order"):
            sent, _, _ = train(y, 2, of=Turned, inputs=True)
        self.assertEqual((len(sent), "inputs" in sent[0]), (2, False))

        sent, _, out = train(numbers, 1)
        self.assertEqual((sent[1]["task"], sent[1]["rows"]), ("regression", 64))
        self.assertAlmostEqual(array.array("f", sent[1]["outputs"])[5], float(out[5]), 5)

        # Several labels a row: the probability of each on its own.
        many = torch.stack([y, x[:, 1] > 0, x[:, 2] > 1], 1).float()
        config = Config()
        config.id2label = dict(enumerate("abc"))
        sent, epochs, logits = train(many, 3, config)
        self.assertEqual((sent[1]["task"], sent[1]["shape"]), ("labels", [64, 3]))
        self.assertEqual(sent[0]["classes"], ["a", "b", "c"])
        self.assertEqual(list(map(ord, sent[1]["y"])), many.int().flatten().tolist())
        for a, b in zip(array.array("f", sent[1]["outputs"]), logits.sigmoid().flatten().tolist()):
            self.assertAlmostEqual(a, b, 5)
        said = logits >= 0
        f1 = 2 * float((said * many).sum()) / float(said.sum() + many.sum())
        self.assertAlmostEqual(epochs[1][0]["validation_f1"], f1, 6)
        self.assertNotIn("validation_accuracy", epochs[1][0])
        # Told by the configuration, or by the labels being floats, with one in every row too.
        one = torch.nn.functional.one_hot(y, 3).float()
        self.assertEqual(train(one, 3, config)[0][1]["task"], "labels")
        config.problem_type = "multi_label_classification"
        self.assertEqual(train(one, 3, config)[0][1]["task"], "labels")

        # An answer for each token, of a model that classifies them: those of a language model,
        # with labels of the same shape, are of the next one.
        class TinyForTokenClassification(Model):
            def forward(self, x, labels=None):
                out = self.net(x).reshape(len(x), 3, 2)
                return {"loss": torch.nn.functional.cross_entropy(out.transpose(1, 2), labels),
                        "logits": out}

        tags = torch.stack([y, 1 - y, torch.full_like(y, -100)], 1)
        Model = TinyForTokenClassification
        sent, epochs, logits = train(tags, 6, Config())
        said = logits.reshape(-1, 3, 2)[:, :2]
        self.assertEqual((sent[1]["shape"], sent[0]["classes"]), ([128, 2], ["low", "high"]))
        for a, b in zip(array.array("f", sent[1]["outputs"]), said.softmax(2).flatten().tolist()):
            self.assertAlmostEqual(a, b, 5)
        right = float((said.argmax(2) == tags[:, :2]).float().mean())
        self.assertAlmostEqual(epochs[1][0]["validation_accuracy"], right, 6)
        TinyForTokenClassification.__name__ = "TinyForCausalLM"
        self.assertEqual(train(tags, 6, Config())[0], [])

    def test_what_if(self):
        # Each branch a Trainer of its own, resumed from a checkpoint of the training,
        # which goes on as it was.
        import torch
        from transformers import Trainer, TrainerCallback, TrainingArguments

        from tycho.hf import TychoCallback

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.net = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.Tanh(),
                                               torch.nn.Dropout(0.2), torch.nn.Linear(8, 1))

            def forward(self, x, labels=None):
                out = self.net(x)
                loss = torch.nn.functional.mse_loss(out, labels) if labels is not None else None
                return {"loss": loss, "logits": out}

        class Ask(TrainerCallback):
            def __init__(self, path, callback):
                self.path, self.callback = path, callback

            def on_epoch_end(self, args, state, control, optimizer=None, **kwargs):
                if round(state.epoch) == 2:
                    # The learning rate it goes on with: the same in a treatment and its
                    # placebo.
                    lr = optimizer.param_groups[0]["lr"]
                    for ref, change, more in [("same", lr, dict(id=1, seeds=[1, 2], epochs=1)),
                                              ("lower", lr / 10, dict(id=2, seeds=[3, 4],
                                                                      epochs=2))]:
                        request = {Atom("ref"): ref, Atom("at"): 1,
                                   Atom("change"): {Atom("learning_rate"): change}}
                        request.update({Atom(k): v for k, v in more.items()})
                        with open(self.path + ".control", "ab") as f:
                            f.write(frame((Atom("tycho_control"), "hf",
                                           (Atom("change"), ref.encode(),
                                            (Atom("what_if"), request)))))
                    self.callback.run._poll(force=True)
                    self.lr = lr

            def on_train_end(self, args, state, control, lr_scheduler=None, **kwargs):
                self.end = (state.global_step, lr_scheduler.get_last_lr()[0])

        # Where each branch ended, and with what learning rate.
        import tycho.hf

        ends = {}
        real = tycho.hf._Branch.on_train_end

        def on_train_end(callback, args, state, control, lr_scheduler=None, **kwargs):
            experiment = 1 if "what if 1:" in callback.run.name else 2
            ends[(experiment, callback.run.role, callback.run.seed)] = (
                state.global_step, lr_scheduler.get_last_lr()[0])
            return real(callback, args, state, control, lr_scheduler=lr_scheduler, **kwargs)

        self.addCleanup(setattr, tycho.hf._Branch, "on_train_end", real)
        tycho.hf._Branch.on_train_end = on_train_end

        def train(d, name, asked):
            x, y = data()
            rows = [{"x": x[i], "labels": y[i]} for i in range(len(x))]
            path = os.path.join(d, name + ".tycho")
            args = TrainingArguments(
                output_dir=os.path.join(d, name), num_train_epochs=3,
                per_device_train_batch_size=8, learning_rate=0.05, logging_steps=4,
                eval_strategy="epoch", save_strategy="no", report_to=[], use_cpu=True,
                disable_tqdm=True, seed=7,
            )
            callback = TychoCallback("hf", path=path, git=False)
            ask = Ask(path, callback)
            torch.manual_seed(0)
            model = Model()
            trainer = Trainer(model=model, args=args, train_dataset=rows, eval_dataset=rows,
                              callbacks=[callback] + ([ask] if asked else []))
            trainer.remove_callback(PrinterCallback)
            trainer.train()
            return path, model, ask

        from transformers import PrinterCallback

        with tempfile.TemporaryDirectory() as d:
            path, asked, ask = train(d, "asked", True)
            plain_path, plain, _ = train(d, "plain", False)

            # The training went on as if the experiments had not happened.
            for a, b in zip(asked.parameters(), plain.parameters()):
                self.assertTrue(torch.equal(a, b))
            ours = [m for m, meta in events(path, "epoch") if meta["run"] == "hf"]
            self.assertEqual(ours, [m for m, _ in events(plain_path, "epoch")])

            branches = {}
            for m, meta in events(path):
                if meta["run"] != "hf":
                    branches.setdefault(meta["run"], []).append((m, meta))
            self.assertEqual(len(branches), 8)
            finals = {}
            for name, evs in branches.items():
                (_, start), = [(m, meta) for m, meta in evs if meta["type"] == "start"]
                w = start["forked_from"]["what_if"]
                self.assertEqual(start["forked_from"]["epoch"], 1)
                epochs = [(m, meta) for m, meta in evs if meta["type"] == "epoch"]
                self.assertEqual([meta["epoch"] for _, meta in epochs],
                                 [2] if w["experiment"] == 1 else [2, 3])
                self.assertTrue(all("validation_loss" in m for m, _ in epochs))
                lower = w["experiment"] == 2 and w["role"] == "treatment"
                self.assertAlmostEqual(start["learning_rate"], ask.lr / 10 if lower else ask.lr)
                self.assertEqual([meta["status"] for _, meta in evs if meta["type"] == "done"],
                                 ["completed"])
                finals[(w["experiment"], w["role"], w["seed"])] = epochs[-1][0]

            # The same batches, in the same order, and the same dropout: a change that
            # changes nothing is its placebo.
            for seed in (1, 2):
                self.assertEqual(finals[(1, "treatment", seed)], finals[(1, "placebo", seed)])
            self.assertNotEqual(finals[(1, "placebo", 1)], finals[(1, "placebo", 2)])
            self.assertNotEqual(finals[(2, "treatment", 3)], finals[(2, "placebo", 3)])
            # The schedule is the training's (a linear decay to 0 at step 24) for the
            # branches that end with it; those that go past train as if it had been
            # planned to their end.
            self.assertEqual(ask.end, (24, 0.0))
            self.assertEqual({k: v for k, v in ends.items() if k[0] == 1},
                             {(1, r, s): (24, 0.0) for r in ("treatment", "placebo")
                              for s in (1, 2)})
            self.assertEqual({v[0] for k, v in ends.items() if k[0] == 2}, {32})

if __name__ == "__main__":
    unittest.main()
