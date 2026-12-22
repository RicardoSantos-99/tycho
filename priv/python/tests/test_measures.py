"""Where the time goes, what each layer gets, and the labels of the validation rows."""

import os
import sys

# The package next to this folder, from wherever the tests are run.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import importlib.util
import math
import tempfile
import time
import unittest

from tycho import Run
from tycho.clock import Clock
from tycho.etf import decode, read_frames
from tycho.labels import Labels

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_NUMPY = importlib.util.find_spec("numpy") is not None


def events(path, kind=None):
    frames, _ = read_frames(path, 0)
    evs = [decode(f) for f in frames][1:]
    return [(m, meta) for (_, m, meta) in evs if kind is None or meta["type"] == kind]


class Files(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.dir.name, "r.tycho")

    def tearDown(self):
        self.dir.cleanup()

    def run_(self, **options):
        return Run("r", path=self.path, git=False, **options)


class TimingTest(Files):
    def test_the_wait_for_data_apart_from_the_steps(self):
        def loader():
            for i in range(6):
                time.sleep(0.02)
                yield i

        run = self.run_(every=2)
        run.start(epochs=1)
        for _ in run.data(loader()):
            time.sleep(0.01)
            run.step(loss=1.0)
        time.sleep(0.03)
        run.epoch(val_loss=1.0)
        run.done()

        (_, meta), = events(self.path, "epoch")
        t = meta["timing"]
        # The first step is apart.
        self.assertEqual(t["steps"], 5)
        self.assertGreater(t["first_step"], 0.009)
        self.assertGreater(t["data"], 0.1)
        self.assertLess(t["data"], 0.3)
        self.assertGreater(t["compute"], 0.045)
        self.assertLess(t["compute"], t["data"])
        self.assertGreater(t["rest"], 0.025)
        self.assertLess(t["overhead"], 0.05)
        self.assertAlmostEqual(t["seconds"],
                               t["first_step"] + t["compute"] + t["data"] + t["overhead"])
        self.assertEqual(meta["language"], "python")
        steps = [m["timing"]["steps"] for _, m in events(self.path, "step")]
        self.assertEqual(sum(steps), 5)

    def test_without_run_data_the_wait_is_not_known(self):
        run = self.run_()
        run.start(epochs=1)
        for _ in range(3):
            run.step(loss=1.0)
        run.epoch()
        run.done()
        (_, meta), = events(self.path, "epoch")
        self.assertIsNone(meta["timing"]["data"])
        self.assertEqual(meta["timing"]["steps"], 2)

    def test_a_pause_is_not_time_of_training(self):
        run = self.run_()
        run.start(epochs=1)
        run.step(loss=1.0)
        check, waits = run.check, [0.0, 0.15, 0.0]
        run.check = lambda: (time.sleep(waits.pop(0)), check())[1]
        for _ in range(2):
            run.step(loss=1.0)
        run.epoch()
        run.done()
        (_, meta), = events(self.path, "epoch")
        self.assertLess(meta["timing"]["seconds"], 0.1)

    def test_the_batches_are_those_given(self):
        run = self.run_()
        batches = [[1, 2], [3]]
        timed = run.data(batches)
        self.assertEqual(len(timed), 2)
        self.assertEqual(list(timed), batches)
        self.assertEqual(list(timed), batches)
        # Left in the middle, or empty.
        for _ in run.data(batches):
            break
        self.assertEqual(list(run.data([])), [])
        run.done()

    def test_every_moment_has_a_kind(self):
        clock = Clock()
        clock.restart(None)
        begun = time.perf_counter()
        clock.step()
        for kind in ("data", "compute", "overhead", "rest"):
            time.sleep(0.005)
            clock.to(kind)
        took = time.perf_counter() - begun
        t = clock.take_epoch(None)
        self.assertAlmostEqual(t["seconds"] + t["rest"], took, delta=0.002)


class LabelsTest(unittest.TestCase):
    def test_batches_of_them(self):
        labels = Labels()
        labels.add([0, 0, 1])
        labels.add([0, 2])
        self.assertEqual(labels.baseline(), {"rows": 5, "accuracy": 0.6})

    def test_what_are_no_classes(self):
        for y in ([0.5, 1.0], [-1, 0, 1], [[1, 1], [0, 1]], [], ["cat"], [[1], [1, 2.5]]):
            self.assertIsNone(Labels(y).baseline(), y)
        self.assertIsNone(Labels(list(range(2000))).baseline())
        labels = Labels([0, 1])
        labels.add([0.5])
        labels.add([0, 1])
        self.assertIsNone(labels.baseline())

    @unittest.skipUnless(HAS_NUMPY, "NumPy is not installed")
    def test_arrays_say_what_lists_do(self):
        import numpy as np

        for y in ([0, 0, 1, 0], [[0], [1], [1]], [[0, 1], [1, 0], [0, 1]],
                  [[2, 2, -100], [2, 5, 5]], [[[0, 1], [1, 1]], [[1, 1], [1, 1]]],
                  [0.0, 1.0, 1.0], [0.5, 1.0], [-1, 0], [[1, 1], [0, 1]], [[1, 0], [0, 0]]):
            self.assertEqual(Labels(np.array(y)).baseline(), Labels(y).baseline(), y)
        self.assertEqual(Labels(np.array([True, False, True])).baseline(),
                         {"rows": 3, "accuracy": 2 / 3})
        # A mask with one channel, and one with a channel per class.
        masks = np.array([[0, 1, 1], [0, 0, 0]])
        whole = {"rows": 6, "accuracy": 4 / 6, "positions": True}
        self.assertEqual(Labels(masks.reshape(2, 1, 1, 3)).baseline(), whole)
        hot = np.moveaxis(np.eye(2)[masks], -1, 1).reshape(2, 2, 1, 3)
        self.assertEqual(Labels(hot).baseline(), whole)


@unittest.skipUnless(HAS_TORCH, "PyTorch is not installed")
class LayersTest(Files):
    def model(self, *widths):
        import torch

        torch.manual_seed(0)
        layers = []
        for a, b in zip(widths, widths[1:]):
            layers += [torch.nn.Linear(a, b), torch.nn.Tanh()]
        return torch.nn.Sequential(*layers[:-1])

    def train(self, model, optimizer, x, y, epochs=2, clip=None, each=None, **options):
        import torch

        run = self.run_(every=2)
        run.start(epochs=epochs, optimizer=optimizer, model=model, **options)
        for _ in range(epochs):
            for i in range(4):
                loss = torch.nn.functional.mse_loss(model(x), y)
                optimizer.zero_grad()
                loss.backward()
                if clip:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
                if each:
                    each(i)
                optimizer.step()
                run.step(loss=loss)
            run.epoch()
        run.done()
        return [meta for _, meta in events(self.path, "epoch")]

    def test_the_numbers(self):
        import torch

        model = self.model(4, 8, 1)
        x, y = torch.randn(16, 4), torch.randn(16, 1)
        before = [model[0].weight.detach().clone()]
        norms = []

        def each(i):
            if i % 2 == 0:
                norms.append(float(model[0].weight.grad.norm()))
            if i == 3:
                before.append(None)

        sgd = torch.optim.SGD(model.parameters(), lr=0.1)
        first, = self.train(model, sgd, x, y, epochs=1, each=each)
        self.assertEqual([layer["name"] for layer in first["layers"]],
                         ["0 (Linear)", "2 (Linear)"])
        layer, now = first["layers"][0], model[0].weight.detach()
        rms = math.sqrt(sum(n * n for n in norms) / len(norms))
        self.assertEqual(len(norms), 2)
        self.assertAlmostEqual(layer["gradient"], rms, places=5)
        self.assertAlmostEqual(layer["weight"], float(now.norm()), places=5)
        self.assertAlmostEqual(layer["update"], float((now - before[0]).norm() / now.norm()),
                               places=5)
        self.assertNotIn("frozen", first)

    def test_clipped_as_the_optimizer_takes_them(self):
        import torch

        model = self.model(4, 8, 1)
        x, y = 100 * torch.randn(16, 4), 1e4 * torch.randn(16, 1)
        metas = self.train(model, torch.optim.SGD(model.parameters(), lr=0.01), x, y, clip=0.5)
        for meta in metas:
            total = math.sqrt(sum(layer["gradient"] ** 2 for layer in meta["layers"]))
            self.assertLessEqual(total, 0.5001)

    def test_how_weights_and_gradients_are_distributed(self):
        import struct

        import torch

        model = torch.nn.Sequential(torch.nn.Linear(200, 150), torch.nn.Tanh(),
                                    torch.nn.Linear(150, 1))
        grads = []

        def each(i):
            grads.append(model[0].weight.grad.clone())

        sgd = torch.optim.SGD(model.parameters(), lr=0.1)
        meta, = self.train(model, sgd, torch.randn(64, 200), torch.randn(64, 1), epochs=1,
                           each=each)

        def close(found, t):
            most = float(t.abs().max())
            self.assertEqual(found["n"], t.numel())
            self.assertAlmostEqual(found["mean"], float(t.mean()), places=5)
            self.assertAlmostEqual(found["sd"], float(t.std(unbiased=False)), places=4)
            self.assertAlmostEqual(found["low"], float(t.min()), places=6)
            self.assertAlmostEqual(found["high"], float(t.max()), places=6)
            curve = [p * most for p in struct.unpack("<101e", found["percentiles"])]
            for i in (0, 10, 50, 90, 100):
                exact = float(torch.quantile(t.flatten(), i / 100))
                self.assertLess(abs(curve[i] - exact), 0.05 * float(t.std()))

        # Of 30,000 weights, the percentiles are those of a sample, and the rest is exact.
        close(meta["layers"][0]["weights"], model[0].weight.detach())
        close(meta["layers"][1]["weights"], model[2].weight.detach())
        # The gradient of the first step of the epoch.
        close(meta["layers"][0]["gradients"], grads[0])

    def test_two_tensors_of_a_layer_are_one_distribution(self):
        import struct

        import torch

        from tycho.layers import Layers

        lstm = torch.nn.ModuleDict({"lstm": torch.nn.LSTM(40, 20)})
        with torch.no_grad():
            lstm["lstm"].weight_hh_l0.fill_(5.0)
        (layer,), _ = Layers(lstm, [], 1).take()
        both = torch.cat([lstm["lstm"].weight_ih_l0.flatten(), lstm["lstm"].weight_hh_l0.flatten()])
        found = layer["weights"]
        self.assertEqual((found["n"], found["high"]), (4800, 5.0))
        self.assertAlmostEqual(found["mean"], float(both.mean()), places=4)
        self.assertAlmostEqual(found["sd"], float(both.std(unbiased=False)), places=4)
        curve = [5 * p for p in struct.unpack("<101e", found["percentiles"])]
        # Two thirds of them are small, and one third is 5.
        self.assertLess(curve[65], 0.23)
        self.assertEqual(set(curve[68:]), {5.0})

    def test_a_frozen_layer_and_one_with_no_use(self):
        import torch

        model = self.model(4, 8, 8, 1)
        model.spare = torch.nn.Linear(3, 3)
        model[0].requires_grad_(False)
        forward = torch.nn.Sequential(*list(model)[:5])
        model.forward = forward.forward
        x, y = torch.randn(16, 4), torch.randn(16, 1)
        first, second = self.train(model, torch.optim.Adam(model.parameters()), x, y)
        self.assertEqual(second["frozen"], ["0 (Linear)"])
        by_name = {layer["name"]: layer for layer in second["layers"]}
        self.assertIsNone(by_name["0 (Linear)"]["gradient"])
        self.assertEqual(by_name["0 (Linear)"]["update"], 0.0)
        self.assertIsNone(by_name["spare"]["gradient"])
        self.assertNotIn("gradients", by_name["spare"])
        self.assertIn("weights", by_name["spare"])
        self.assertGreater(by_name["2 (Linear)"]["gradient"], 0)

    def test_the_training_is_the_same_with_it(self):
        import torch

        def trained(**options):
            model = torch.nn.Sequential(torch.nn.Linear(400, 300), torch.nn.Dropout(0.5),
                                        torch.nn.Linear(300, 1))
            torch.manual_seed(3)
            for p in model.parameters():
                torch.nn.init.normal_(p, std=0.01)
            adam = torch.optim.Adam(model.parameters())
            run = self.run_(every=1)
            run.start(optimizer=adam, **{k: model for k in options})
            for _ in range(2):
                for x in run.data([torch.randn(8, 400) for _ in range(3)]):
                    loss = model(x).square().mean()
                    adam.zero_grad()
                    loss.backward()
                    adam.step()
                    run.step(loss=loss)
                run.epoch()
            run.done()
            return [p.detach().clone() for p in model.parameters()]

        for a, b in zip(trained(), trained(model=True)):
            self.assertTrue(torch.equal(a, b))

    def test_broken_weights(self):
        import torch

        model = self.model(4, 8, 1)
        x, y = torch.randn(16, 4), torch.full((16, 1), math.nan)
        first, _ = self.train(model, torch.optim.SGD(model.parameters(), lr=0.1), x, y)
        self.assertEqual(first["layers"][0]["weight"], "nan")
        self.assertEqual(first["layers"][0]["gradient"], "nan")
        self.assertEqual(first["layers"][0]["update"], "nan")
        self.assertIsNone(first["layers"][0]["weights"]["percentiles"])
        self.assertEqual(first["layers"][0]["weights"]["mean"], "nan")

    def nan_at(self, wrong, steps=7, every=4, told=lambda run, loss: run.step(loss=loss),
               before=False):
        """The first NaN told by a training that is made to have one."""
        import torch

        torch.manual_seed(0)
        if os.path.exists(self.path):
            os.remove(self.path)
        model = self.model(4, 8, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        run = self.run_(every=every)
        run.start(epoch=0, model=model, optimizer=optimizer)
        for i in range(1, steps + 1):
            x = torch.randn(16, 4)
            loss = wrong(i, model, x)
            optimizer.zero_grad()
            loss.backward()
            if before:
                told(run, loss)
            optimizer.step()
            if not before:
                told(run, loss)
        run.epoch()
        run.done()
        return [(m.get("loss"), meta["step"], meta["first_nan"])
                for m, meta in events(self.path) if meta.get("first_nan")]

    def test_where_the_first_nan_was_born(self):
        import torch

        def data(i, model, x):  # a row of the batch is NaN
            return model(x * (math.nan if i == 3 else 1)).square().mean()

        (loss, at, first), = self.nan_at(data)
        self.assertEqual((loss, at, first["step"], first["source"]), ("nan", 3, 3, "loss"))
        self.assertGreater(first["value"], 0)

        def back(i, model, x):  # the root of 0 is 0, and its slope infinite
            out = model(x)
            return out.square().mean() + ((out * 0).abs().sum().sqrt() if i == 2 else 0)

        (loss, at, first), = self.nan_at(back)
        self.assertEqual((loss, at, first["step"], first["source"]), ("nan", 3, 2, "gradient"))
        # Seen at a step event, before the loss.
        (loss, at, first), = self.nan_at(back, steps=2, every=2)
        self.assertEqual((at, first["step"], first["source"]), (2, 2, "gradient"))
        self.assertIsInstance(loss, float)
        # Told before the optimizer's step.
        for wrong, source in ((lambda *a: back(a[0] - 2, *a[1:]), "gradient"),
                              (lambda *a: data(a[0] - 2, *a[1:]), "loss")):
            (_, at, first), = self.nan_at(wrong, before=True)
            self.assertEqual((at, first["step"], first["source"]),
                             (5, 4 if source == "gradient" else 5, source))
        # Too early to know the order, or without the loss, less is said.
        (_, at, first), = self.nan_at(lambda *a: data(a[0] + 1, *a[1:]), before=True)
        self.assertEqual((at, first["step"], first["source"]), (2, 2, None))
        (_, at, first), = self.nan_at(back, told=lambda run, loss: run.step())
        self.assertEqual((at, first["step"], first["source"]), (4, 2, "step"))
        self.assertEqual(self.nan_at(lambda i, model, x: model(x).square().mean()), [])

    def test_a_nan_that_passes_and_another_one(self):
        def wrong(i, model, x):  # (the steps that would break the weights are left out)
            for p in model.parameters():
                p.register_hook(lambda g: g.nan_to_num(0.0)) if i == 1 else None
            return model(x).square().mean() * (math.nan if i in (3, 9) else 1)

        found = self.nan_at(wrong, steps=12)
        self.assertEqual([(at, f["step"], f["source"]) for _, at, f in found],
                         [(3, 3, "loss"), (9, 9, "loss")])

    def test_tied_recurrent_and_wrapped(self):
        import torch

        class Text(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.embedding = torch.nn.Embedding(10, 6)
                self.lstm = torch.nn.LSTM(6, 6, batch_first=True)
                self.norm = torch.nn.LayerNorm(6)
                self.head = torch.nn.Linear(6, 10)
                self.head.weight = self.embedding.weight
                self.scale = torch.nn.Parameter(torch.ones(2, 2))

        from tycho.layers import Layers, _clean

        layers = Layers(torch.nn.DataParallel(Text()), [], 1)
        self.assertEqual([name for name, _ in layers._layers()],
                         ["scale", "embedding", "lstm"])
        self.assertEqual(len(dict(layers._layers())["lstm"]), 2)
        self.assertEqual(_clean("_orig_mod.a.b"), "a.b")

    def test_a_layer_that_changes_shape_or_comes_later(self):
        import torch

        model = torch.nn.Sequential(torch.nn.LazyLinear(5), torch.nn.Linear(5, 1))
        x, y = torch.randn(16, 4), torch.randn(16, 1)
        sgd = torch.optim.SGD(model.parameters(), lr=0.1)
        first, second = self.train(model, sgd, x, y)
        self.assertEqual([la["update"] is None for la in first["layers"]], [True, False])
        self.assertEqual([la["update"] is None for la in second["layers"]], [False, False])

    def test_what_breaks_it_does_not_stop_the_training(self):
        import torch

        model = self.model(4, 8, 1)
        x, y = torch.randn(16, 4), torch.randn(16, 1)

        def each(i):
            model.named_modules = None

        with self.assertWarnsRegex(RuntimeWarning, "stopped measuring the layers"):
            metas = self.train(model, torch.optim.SGD(model.parameters(), lr=0.1), x, y,
                               each=each)
        self.assertEqual(len(metas), 2)
        self.assertNotIn("layers", metas[0])

    def test_nothing_is_left_in_the_optimizer(self):
        import torch

        model = self.model(4, 8, 1)
        sgd = torch.optim.SGD(model.parameters(), lr=0.1)
        self.train(model, sgd, torch.randn(16, 4), torch.randn(16, 1))
        self.assertFalse(sgd._optimizer_step_post_hooks)

    def test_two_optimizers_as_in_a_gan(self):
        import torch

        a, b = self.model(4, 4, 1), self.model(4, 4, 1)
        both = torch.nn.ModuleDict({"a": a, "b": b})
        oa, ob = (torch.optim.SGD(m.parameters(), lr=0.1) for m in (a, b))
        run = self.run_()
        run.start(optimizer=[oa, ob], model=both)
        for _ in range(3):
            for m, o in ((a, oa), (b, ob)):
                o.zero_grad()
                m(torch.ones(8, 4)).square().mean().backward()
                o.step()
            run.step(a_loss=1.0, b_loss=1.0)
        run.epoch()
        run.done()
        (_, meta), = events(self.path, "epoch")
        self.assertEqual([la["name"] for la in meta["layers"]],
                         ["a.0 (Linear)", "a.2 (Linear)", "b.0 (Linear)", "b.2 (Linear)"])
        self.assertTrue(all(la["gradient"] > 0 for la in meta["layers"]))


class WhatHealthNeedsTest(Files):
    def test_the_labels_and_the_loss_of_each_row(self):
        run = self.run_()
        run.start(validation_labels=[0, 0, 0, 1])
        run.step(loss=2.5, batch=[[[0.0]] * 8])
        losses = [float(i % 10) for i in range(57)]
        run.epoch(val_loss=losses)
        run.epoch(val_loss=losses[:20])
        run.done()
        (first, a), (second, b) = events(self.path, "epoch")
        self.assertEqual(a["baseline"], {"rows": 4, "accuracy": 0.75})
        self.assertAlmostEqual(first["validation_loss"], sum(losses) / 57)
        self.assertEqual(a["validation_parts"], [float(i) for i in range(10)])
        self.assertAlmostEqual(second["validation_loss"], 4.5)
        self.assertNotIn("validation_parts", b)

    @unittest.skipUnless(HAS_TORCH, "PyTorch is not installed")
    def test_the_first_loss(self):
        import torch

        for rows, expected in ((8, 3.0), (4, None)):
            path = os.path.join(self.dir.name, "f%d.tycho" % rows)
            run = Run("f", path=path, git=False, every=2)
            run.start()
            for x, _ in run.data([(torch.ones(rows, 2), torch.ones(rows))] * 4):
                run.step(loss=3.0 - run._epoch_step)
            run.done()
            self.assertEqual(events(path, "step")[0][1].get("first_loss"), expected)


if __name__ == "__main__":
    unittest.main()
