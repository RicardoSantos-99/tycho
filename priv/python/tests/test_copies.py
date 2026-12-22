"""How a model copies its input, as a run sends it."""

import os
import sys

# The package next to this folder, from wherever the tests are run.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import importlib.util
import tempfile
import unittest
import warnings

from tycho import Run
from tycho.copies import Copies
from tycho.etf import decode, read_frames

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_NUMPY = importlib.util.find_spec("numpy") is not None
HAS_PANDAS = importlib.util.find_spec("pandas") is not None


def of(*args, **kwargs):
    return Copies().of(*args, **kwargs)[0]


@unittest.skipIf(HAS_NUMPY, "only without NumPy")
class WithoutNumpyTest(unittest.TestCase):
    def test_it_says_what_is_missing(self):
        with self.assertRaisesRegex(ValueError, "NumPy, which is not installed"):
            of([[1.0, 2.0]], [[1.0, 2.0]])


@unittest.skipUnless(HAS_NUMPY, "needs NumPy")
class OfTest(unittest.TestCase):
    def setUp(self):
        import numpy as np

        self.np = np
        self.floats = lambda data: np.frombuffer(data, "<f4")
        self.ints = lambda data: np.frombuffer(data, "<i4").tolist()

    def test_the_numbers_by_hand(self):
        x = [[0.0, 1.0], [2.0, 1.0], [0.0, 1.0], [5.0, 5.0]]
        copies = [[0.0, 1.0], [2.0, 0.0], [1.0, 1.0], [1.0, 1.0]]
        found, metrics = Copies().of(x, copies, anomalies=[0, 0, 0, 1], features=["a", "b"])
        self.assertEqual((found["task"], found["shape"], found["rows"]), ("copies", [4, 1], 4))
        self.assertEqual(self.floats(found["outputs"]).tolist(), [0.0, 0.5, 0.5, 16.0])
        self.assertEqual((found["y"], found["features"]), (b"\0\0\0\1", ["a", "b"]))
        self.assertEqual(self.ints(found["index"]), [0, 1, 2, 3])
        self.assertEqual(metrics, {"auc": 1.0, "average_precision": 1.0})

        sent = found["copies"]
        self.assertEqual(sent["shape"], [4, 2])
        # The means of the normal rows are 2/3 and 1.
        away = [[4 / 9, 0], [16 / 9, 0], [4 / 9, 0], [(5 - 2 / 3) ** 2, 16]]
        self.np.testing.assert_allclose(self.floats(sent["varies"]), [8 / 9, 0], atol=1e-6)
        self.np.testing.assert_allclose(self.floats(sent["distances"]),
                                        [sum(row) / 2 for row in away], rtol=1e-6)
        self.np.testing.assert_allclose(self.floats(sent["usual"]), [1 / 3, 1 / 3], rtol=1e-6)
        self.assertEqual(self.floats(sent["odd"]).tolist(), [16.0, 16.0])
        # Of the same error, the later row first.
        self.assertEqual((self.ints(sent["worst"]), self.ints(sent["best"])), ([3, 2, 1, 0], [3]))
        self.assertEqual(self.floats(sent["x"]).tolist(), [5, 5, 0, 1, 2, 1, 0, 1])
        self.assertEqual(self.floats(sent["copied"]).tolist(), [1, 1, 1, 1, 2, 0, 0, 1])
        self.assertIsNone(sent["shuffled"])

    def test_nothing_is_known_of_the_rows(self):
        found, metrics = Copies().of([[1.0], [2.0]], [[1.0], [1.0]])
        self.assertEqual((found["y"], metrics, found["copies"]["odd"]), (None, {}, None))
        self.assertEqual(found["copies"]["best"], b"")
        self.assertNotIn("features", found)

    def test_a_model_is_asked_for_the_copies_and_for_those_of_shuffled_rows(self):
        np = self.np
        z = np.random.default_rng(0).normal(size=(3000, 1)).astype("float32")
        x = np.concatenate([z, z, z], 1)
        asked = []

        def model(rows):
            asked.append(len(rows))
            return np.repeat(rows.mean(1, keepdims=True), 3, 1)

        copies = Copies()
        first, _ = copies.of(x, model)
        # At most 1024 at once: the 3000 rows, and 1000 of the 2000 that are sent.
        self.assertEqual(asked, [1024, 1024, 952, 1000])
        auc, by_mean = first["copies"]["shuffled"]
        self.assertGreater(auc, 0.99)
        self.assertLess(by_mean, 0.75)
        self.assertEqual(first["shape"], [2000, 1])
        # The same ones at the next epoch.
        self.assertEqual(copies.of(x, model)[0], first)
        # Only of tables: shuffled pixels say nothing.
        images = of(x.reshape(-1, 1, 3, 1), lambda rows: rows * 0.5)
        self.assertEqual(images["copies"]["shape"], [2000, 1, 3, 1])
        self.assertIsNone(images["copies"]["shuffled"])

    def test_which_rows_are_sent(self):
        np = self.np
        x = np.arange(20000, dtype="float32").reshape(-1, 2)
        odd = np.zeros(10000, int)
        odd[::100] = 1
        self.assertEqual(of(x, x)["shape"], [2000, 1])
        # All of them, for the 100 anomalies.
        self.assertEqual(of(x, x, anomalies=odd)["shape"], [10000, 1])
        few = Copies().of(x, x * 0.5, anomalies=odd, samples=50, index=range(5, 10005))
        self.assertEqual((few[0]["shape"], few[0]["rows"]), ([50, 1], 10005))
        self.assertEqual(self.ints(few[0]["index"])[:2], [5, 209])
        # The metrics are of all the rows.
        self.assertEqual(few[1], Copies().of(x, x * 0.5, anomalies=odd)[1])

    def test_copies_that_are_no_numbers(self):
        found, metrics = Copies().of([[1.0, 2.0], [2.0, 2.0]], [[float("nan"), 2.0], [2.0, 2.0]],
                                     anomalies=[1, 0])
        errors = self.floats(found["outputs"])
        self.assertTrue(self.np.isnan(errors[0]) and errors[1] == 0)
        sent = found["copies"]
        self.assertEqual((metrics, sent["usual"], sent["worst"], sent["x"]), ({}, None, b"", b""))

    def test_what_is_asked_wrongly(self):
        x = [[0.0, 1.0], [1.0, 1.0], [2.0, 1.0]]
        for words, args in [
            ("every value of its row", dict(copies=[[1.0]] * 3)),
            ("every value of its row", dict(copies=x[:2])),
            ("gives 2 things", dict(copies=lambda x: (x, x))),
            ("says it of 2 rows", dict(copies=x, anomalies=[0, 1])),
            ("1 for each row", dict(copies=x, anomalies=[0, 1, 2])),
            ("1 for each row", dict(copies=x, anomalies=["a", "b", "c"])),
            ("0 of the 3 rows", dict(copies=x, anomalies=[0, 0, 0])),
            ("names", dict(copies=x, features=["a"])),
            ("samples", dict(copies=x, samples=0)),
            ("index", dict(copies=x, index=[1])),
            ("NaN or infinite", dict(x=[[float("nan"), 1.0]], copies=[[1.0, 1.0]])),
            ("rows of values", dict(x=[1.0, 2.0], copies=[1.0, 2.0])),
            ("rows of numbers", dict(x=[["a"]], copies=[["a"]])),
        ]:
            with self.subTest(words, args=args), self.assertRaisesRegex(ValueError, words):
                of(**{"x": x, **args})

    def test_other_rows_at_the_next_epoch(self):
        copies, x = Copies(), [[0.0, 1.0], [1.0, 1.0], [2.0, 1.0]]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            copies.of(x, x)
            copies.of(x, x)
        with self.assertWarnsRegex(RuntimeWarning, "a loader that shuffles"):
            copies.of(x[::-1], x[::-1])

    @unittest.skipUnless(HAS_PANDAS, "needs pandas")
    def test_a_table(self):
        import pandas as pd

        table = pd.DataFrame({"age": [1.0, 2.0, 3.0], "income": [4.0, 6.0, 9.0]})
        found = of(table, lambda t: t[["age", "income"]] * 0.5)
        self.assertEqual(found["features"], ["age", "income"])
        self.assertIsNotNone(found["copies"]["shuffled"])

    @unittest.skipUnless(HAS_TORCH, "needs PyTorch")
    def test_a_module_is_asked_as_when_it_is_used(self):
        import torch

        net = torch.nn.Sequential(torch.nn.Linear(3, 3), torch.nn.Dropout(0.9))
        net[0].eval()  # frozen: it stays so
        x = torch.randn(50, 3, dtype=torch.float32)
        found = of(x, net)
        self.assertEqual([m.training for m in net.modules()], [True, False, True])
        self.assertTrue(all(p.grad is None for p in net.parameters()))
        with torch.no_grad():
            errors = ((net[0](x) - x) ** 2).mean(1).numpy()
        self.np.testing.assert_allclose(self.floats(found["outputs"]), errors, rtol=1e-5)

        class Broken(torch.nn.Module):
            def forward(self, x):
                raise RuntimeError("no")

        broken = Broken()
        with self.assertRaisesRegex(RuntimeError, "no"):
            of(x, broken)
        self.assertTrue(broken.training)


@unittest.skipUnless(HAS_NUMPY, "needs NumPy")
class RunTest(unittest.TestCase):
    def test_the_epoch_has_how_well_the_anomalies_come_first(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "r.tycho")
            run = Run("r", path=path, git=False)
            x = [[0.0, 1.0], [1.0, 1.0], [9.0, 1.0]]
            for _ in range(2):
                run.copies(x, lambda x: [[0.0, 1.0]] * len(x), anomalies=[0, 0, 1])
                run.epoch(validation_loss=1.0)
            run.copies(x, x)
            run.epoch(validation_loss=1.0)
            run.done()
            frames, _ = read_frames(path, 0)
            evs = [decode(f)[1:] for f in frames][1:]
            sent = [meta for _, meta in evs if meta["type"] == "predictions"]
            self.assertEqual([meta["epoch"] for meta in sent], [0, 1, 2])
            self.assertIsNone(sent[2]["predictions"]["y"])
            epochs = [m for m, meta in evs if meta["type"] == "epoch"]
            self.assertEqual(epochs[1]["validation_auc"], 1.0)
            self.assertEqual(epochs[1]["validation_average_precision"], 1.0)
            self.assertNotIn("validation_auc", epochs[2])


if __name__ == "__main__":
    unittest.main()
