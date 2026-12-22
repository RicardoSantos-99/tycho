"""The predictions of a model for a fixed set of rows, as a run sends them."""

import os
import sys

# The package next to this folder, from wherever the tests are run.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import array
import importlib.util
import math
import tempfile
import unittest
import warnings

from tycho import Run
from tycho.etf import decode, read_frames
from tycho.positions import Positions
from tycho.predictions import Predictions

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_NUMPY = importlib.util.find_spec("numpy") is not None
HAS_PANDAS = importlib.util.find_spec("pandas") is not None


def floats(data, kind="f"):
    a = array.array(kind)
    a.frombytes(data)
    if sys.byteorder != "little":
        a.byteswap()
    return a.tolist()


def of(*args, **kwargs):
    return Predictions().of(*args, **kwargs)[0]


class OfTest(unittest.TestCase):
    def test_probabilities_of_logits_and_of_a_sigmoid(self):
        found, metrics, baseline = Predictions().of([0, 1, 1], logits=[[2.0, 0.0], [0.0, 1.0], [3.0, 0.0]])
        self.assertEqual((found["task"], found["shape"], found["rows"]), ("classification", [3, 2], 3))
        self.assertAlmostEqual(floats(found["outputs"])[0], 1 / (1 + math.exp(-2)), 6)
        self.assertEqual(floats(found["y"]), [0, 1, 1])
        self.assertEqual(floats(found["index"], "i"), [0, 1, 2])
        self.assertAlmostEqual(metrics["accuracy"], 2 / 3)
        self.assertEqual(baseline, {"rows": 3, "accuracy": 2 / 3})

        found, metrics, _ = Predictions().of([[0.0], [1.0]], logits=[[-800.0], [math.inf]])
        self.assertEqual(floats(found["outputs"]), [0.0, 1.0])
        self.assertEqual((found["shape"], metrics), ([2, 1], {"accuracy": 1.0}))
        # The cut of a probability is a half, that of a logit is 0.
        self.assertEqual(Predictions().of([0, 1], probs=[0.4, 0.6])[1]["accuracy"], 1.0)
        self.assertEqual(Predictions().of([0, 1], logits=[0.4, 0.6])[1]["accuracy"], 0.5)

    def test_one_hot_labels_and_scores_that_do_not_add_up(self):
        found = of([[1, 0], [0, 1]], probs=[[0.5, 0.5], [0.2, 0.2]])
        self.assertEqual(floats(found["y"]), [0, 1])
        self.assertEqual(floats(found["outputs"]), [0.5] * 4)

    def test_what_is_not_a_number_is_told_as_it_is(self):
        out = floats(of([0, 1], logits=[[math.nan, 1.0], [1.0, 1.0]])["outputs"])
        self.assertTrue(math.isnan(out[0]) and math.isnan(out[1]))
        self.assertEqual(out[2:], [0.5, 0.5])
        self.assertEqual(floats(of([0.0], values=[1e300])["outputs"]), [math.inf])

    def test_numbers(self):
        found, metrics, baseline = Predictions().of([[1.5], [2.0]], values=[1.0, 3.0], inputs=[4, 5])
        self.assertEqual((found["task"], metrics, baseline), ("regression", {}, None))
        self.assertEqual((floats(found["y"]), floats(found["outputs"])), ([1.5, 2.0], [1.0, 3.0]))
        self.assertEqual((found["inputs"]["shape"], found["inputs"]["type"]), ([2, 1], "s32"))

    def test_the_rows_are_spread_over_the_data(self):
        y = [i % 3 for i in range(10001)]
        index = floats(of(y, probs=[[0.2, 0.3, 0.5]] * len(y))["index"], "i")
        self.assertEqual((len(index), index[0], index[-1]), (2000, 0, 10000))
        self.assertEqual(sorted(set(index)), index)
        # Those given of the data say where they are in it.
        found = of([0, 1, 0], probs=[0.1] * 3, index=[5, 90, 7], samples=2)
        self.assertEqual((floats(found["index"], "i"), found["rows"]), ([5, 7], 91))

    def test_many_classes_take_fewer_rows_and_a_rare_one_more(self):
        y = [0] * 3000
        self.assertEqual(of(y, probs=[[1.0] + [0.0] * 499] * 3000)["shape"], [400, 500])
        y = [int(i % 50 == 0) for i in range(30000)]
        found = of(y, probs=[0.1] * 30000)
        self.assertGreaterEqual(sum(floats(found["y"])), 250)
        self.assertLessEqual(found["shape"][0], 20000)

    def test_the_inputs_and_the_names_go_once(self):
        sent = Predictions()
        given = dict(probs=[0.1, 0.9], inputs=["one", "two"], classes={0: "no", 1: "yes"})
        first = sent.of([0, 1], **given)[0]
        self.assertEqual((first["texts"], first["classes"]), (["one", "two"], ["no", "yes"]))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            again = sent.of([0, 1], **given)[0]
        self.assertFalse({"texts", "classes"} & set(again))
        with self.assertWarnsRegex(RuntimeWarning, "not those of the epoch before"):
            other = sent.of([1, 0], **given)[0]
        self.assertIn("texts", other)
        # As the strings of an Elixir cell come to a Python one.
        found = of([0, 1], probs=[0.1, 0.9], inputs=["á".encode(), b"two"], classes=[b"no", b"yes"])
        self.assertEqual((found["texts"], found["classes"]), (["á", "two"], ["no", "yes"]))

    def test_what_is_wrong_is_said(self):
        for words, args, kwargs in [
            ("give probs=", ([0, 1],), {}),
            ("give probs=", ([0],), dict(probs=[0.1], values=[1.0])),
            ("2 rows of probs for 3 labels", ([0, 1, 1],), dict(probs=[0.1, 0.2])),
            ("no rows", ([],), dict(probs=[])),
            ("between 0 and 1", ([0, 1],), dict(probs=[-3.0, 2.0])),
            ("label 5 out of the 2 classes", ([0, 5],), dict(probs=[[0.5, 0.5]] * 2)),
            ("class indices", ([0.5, 1.0],), dict(probs=[0.1, 0.2])),
            ("not one-hot", ([[1, 2], [0, 1]],), dict(probs=[[0.5, 0.5]] * 2)),
            ("3 labels a row .* have 2", ([[1, 1, 0], [0, 1, 0]],), dict(probs=[[0.5, 0.5]] * 2)),
            ("3 labels a row .* have 1", ([[1, 1, 0], [0, 1, 0]],), dict(probs=[0.5, 0.5])),
            ("0 and 1 for each label", ([0, 2],), dict(probs=[0.5, 0.5], task="labels")),
            ("between 0 and 1", ([[1, 1], [0, 1]],), dict(probs=[[3.0, 0.5]] * 2)),
            ("task", ([0, 1],), dict(values=[0.5, 0.5], task="labels")),
            ("task", ([0, 1],), dict(probs=[0.5, 0.5], task="regression")),
            ("one answer for each row", ([0],), dict(probs=[[[0.5, 0.5]]])),
            ("different sizes", ([0, 1],), dict(logits=[[1.0, 2.0], [1.0]])),
            ("one number for each row", ([1.0],), dict(values=[[1.0, 2.0]])),
            ("samples", ([0],), dict(probs=[0.1], samples=0)),
            ("index: 1 rows", ([0, 1],), dict(probs=[0.1, 0.2], index=[3])),
            ("inputs: 1 rows", ([0, 1],), dict(probs=[0.1, 0.2], inputs=[3])),
        ]:
            with self.subTest(words), self.assertRaisesRegex(ValueError, words):
                of(*args, **kwargs)

    def test_several_labels_a_row(self):
        y = [[1, 0, 0], [1, 1, 0], [0, 0, 0], [0, 1, 0]]
        p = [[0.9, 0.2, 0.1], [0.4, 0.7, 0.6], [0.6, 0.7, 0.1], [0.1, 0.3, 0.2]]
        found, metrics, baseline = Predictions().of(y, probs=p, classes=["a", "b", "c"])
        self.assertEqual((found["task"], found["shape"], found["rows"]), ("labels", [4, 3], 4))
        self.assertEqual(list(found["y"]), [v for r in y for v in r])
        for a, b in zip(floats(found["outputs"]), [v for r in p for v in r]):
            self.assertAlmostEqual(a, b, 6)
        self.assertEqual((found["classes"], baseline), (["a", "b", "c"], None))
        # 5 answers, 2 of the 4 labels there are.
        self.assertAlmostEqual(metrics["f1"], 2 * 2 / (5 + 4))
        # Of a, the first and the third; of b, two that are alike and then the last; none has c.
        self.assertAlmostEqual(metrics["average_precision"], ((1 + 2 / 3) / 2 + (1 / 2 + 2 / 3) / 2) / 2)

        # Logits are of each on its own, however large, and add up to nothing.
        found = of(y, logits=[[0.0, 800.0, -800.0]] * 4)
        self.assertEqual(floats(found["outputs"])[:3], [0.5, 1.0, 0.0])
        # One label in every row is a class, unless it is said.
        one, out = [[1, 0], [0, 1]], [[0.0, 0.0], [0.0, 0.0]]
        self.assertEqual(of(one, logits=out)["task"], "classification")
        self.assertEqual(of(one, logits=out, task="labels")["task"], "labels")
        self.assertEqual(of([0, 1], logits=[0.0, 0.0], task="labels")["shape"], [2, 1])
        # A NaN says nothing, and is sent as it is.
        found, metrics, _ = Predictions().of(y, probs=[[math.nan, 0.5, 0.5]] * 4)
        self.assertEqual((metrics, math.isnan(floats(found["outputs"])[0])), ({}, True))

    def test_several_labels_send_fewer_rows_the_more_there_are(self):
        y, p = [[1] * 200, [0] * 200] * 1500, [[0.5] * 200] * 3000
        found = of(y, probs=p)
        self.assertEqual((found["shape"], found["rows"]), ([1000, 200], 3000))
        self.assertEqual(of(y, probs=p, samples=10)["shape"], [10, 200])

    @unittest.skipUnless(HAS_TORCH and HAS_NUMPY, "torch and NumPy are not installed")
    def test_several_labels_as_tensors_arrays_and_lists(self):
        import torch

        # (Rounded, for some to be alike.)
        torch.manual_seed(1)
        out = (torch.randn(3000, 6) * 8).round() / 8
        y = (torch.rand(3000, 6) < torch.tensor([0.5, 0.2, 0.05, 0.01, 0, 1])).float()
        lists, metrics, _ = Predictions().of(y.tolist(), logits=out.tolist())
        for a, b in [(y, out), (y.bool(), out), (y.numpy(), out.numpy()), (y.long(), out.double())]:
            found, again, baseline = Predictions().of(a, logits=b)
            self.assertEqual((baseline, found["y"], found["index"]), (None, lists["y"], lists["index"]))
            for u, v in zip(floats(found["outputs"]), floats(lists["outputs"])):
                self.assertAlmostEqual(u, v, 6)
            self.assertEqual(sorted(again), ["average_precision", "f1"])
            for k in again:
                self.assertAlmostEqual(again[k], metrics[k], 9)

    @unittest.skipUnless(HAS_TORCH and HAS_NUMPY, "torch and NumPy are not installed")
    def test_tensors_arrays_and_lists_say_the_same(self):
        import torch

        y, out = torch.randint(0, 4, (3000,)), torch.randn(3000, 4)
        x = torch.randn(3000, 2)
        of_lists = Predictions().of(y.tolist(), logits=out.tolist(), inputs=x.tolist())
        for y, out, x in [(y, out, x), (y.numpy(), out.numpy(), x.numpy())]:
            found, metrics, baseline = Predictions().of(y, logits=out, inputs=x)
            self.assertEqual((metrics, baseline), of_lists[1:])
            self.assertEqual(found, of_lists[0])
        with torch.no_grad():
            half = of([0, 1], logits=torch.ones(2, 2, dtype=torch.bfloat16))
        self.assertEqual(floats(half["outputs"]), [0.5] * 4)

    @unittest.skipUnless(HAS_NUMPY, "NumPy is not installed")
    def test_images_go_small_with_their_channels_last(self):
        import numpy as np

        x = np.zeros((2000, 3, 64, 64), "float32")
        x[:, 0] = 1.0
        x[:, 1] = -1.0
        inputs = of([0] * 2000, probs=[0.1] * 2000, inputs=x)["inputs"]
        self.assertEqual((inputs["shape"], inputs["type"]), ([2000, 32, 32, 3], "u8"))
        self.assertEqual(list(inputs["data"][:6]), [255, 0, 128] * 2)
        self.assertLessEqual(len(inputs["data"]), 8_000_000)
        with self.assertWarnsRegex(RuntimeWarning, "not shown"):
            self.assertNotIn("inputs", of([0], probs=[0.1], inputs=np.zeros((1, 2, 3, 4, 5))))

    @unittest.skipUnless(HAS_PANDAS, "pandas is not installed")
    def test_a_table_of_pandas(self):
        import pandas as pd

        x = pd.DataFrame({"age": [30, None], "name": ["b", "a"], "member": [True, False]})
        found = of(pd.Series([0, 1]), probs=pd.Series([0.1, 0.2]), inputs=x)
        self.assertEqual((found["features"], found["inputs"]["shape"]), (["age", "name", "member"], [2, 3]))
        self.assertEqual(found["categories"], [None, ["a", "b"], None])
        self.assertEqual(floats(found["inputs"]["data"])[:3], [30, 1, 1])
        self.assertTrue(math.isnan(floats(found["inputs"]["data"])[3]))
        self.assertNotIn("categories", of([0, 1], probs=[0.1, 0.2], inputs=x[["age"]]))
        for texts in (x["name"], x[["name"]]):  # all different: the rows are those texts
            self.assertEqual(of([0, 1], probs=[0.1, 0.2], inputs=texts)["texts"], ["b", "a"])

    @unittest.skipUnless(HAS_PANDAS, "pandas is not installed")
    def test_the_columns_of_texts_of_a_table(self):
        import decimal
        import pandas as pd

        n = 300
        y, probs = [0, 1] * 150, [0.1, 0.8] * 150
        x = pd.DataFrame({
            "size": pd.Categorical(["large", "small", None] * 100,
                                   categories=["small", "medium", "large"], ordered=True),
            "mixed": [1, "b", None] * 100,
            "price": [decimal.Decimal("1.5"), None, decimal.Decimal(2)] * 100,
            "count": pd.array([1, None, 3] * 100, dtype="Int64"),
            "id": ["row %d" % i for i in range(n)],
            "day": pd.date_range("2020-01-01", periods=n),
        }, index=range(1000, 1000 + n))
        with self.assertWarnsRegex(RuntimeWarning, "the columns id, day: "):
            found = of(y, probs=probs, inputs=x)
        self.assertEqual(found["features"], ["size", "mixed", "price", "count"])
        self.assertEqual(found["categories"], [["small", "large"], ["1", "b"], None, None])
        data = floats(found["inputs"]["data"])
        self.assertEqual((data[:4], data[4:6], data[10:12]), ([1, 0, 1.5, 1], [0, 1], [2, 3]))
        self.assertTrue(all(math.isnan(v) for v in data[6:10]))
        # Only those of the rows that are sent count, and the names given are those of all.
        found = of(y, probs=probs, inputs=x[["size", "id"]], samples=50, features=["a", "b"])
        self.assertEqual((found["features"], found["inputs"]["shape"]), (["a", "b"], [50, 2]))
        with self.assertRaisesRegex(ValueError, "1 names for 2 columns"):
            of(y, probs=probs, inputs=x[["size", "id"]], features=["a"])
        with self.assertWarns(RuntimeWarning):
            self.assertNotIn("inputs", of(y, probs=probs, inputs=x[["day"]]))

    def test_a_function_gives_the_rows_asked(self):
        p, asked = Predictions(), []

        def give(rows):
            asked.append(rows)
            return None if len(asked) == 1 else ["row %d" % i for i in rows]

        y, probs = [0, 1] * 50, [0.2, 0.8] * 50
        first, again, last = (p.of(y, probs=probs, inputs=give, samples=3)[0] for _ in range(3))
        self.assertEqual(asked, [[0, 50, 99]] * 2)  # until it gives them
        self.assertNotIn("texts", first)
        self.assertEqual(again["texts"], ["row 0", "row 50", "row 99"])
        self.assertNotIn("texts", last)
        with self.assertRaisesRegex(ValueError, "2 rows for 3"):
            Predictions().of(y, probs=probs, inputs=lambda rows: ["a", "b"], samples=3)


@unittest.skipUnless(HAS_TORCH and HAS_NUMPY, "torch and NumPy are not installed")
class PositionsTest(unittest.TestCase):
    def test_the_pixels_of_a_mask(self):
        import torch

        torch.manual_seed(0)
        out, y = torch.randn(6, 3, 40, 50), torch.randint(0, 3, (6, 40, 50))
        y[0, :10], y[1, 5] = 255, -100
        found, metrics, baseline = Predictions().of(y, logits=out, classes=["a", "b", "c"])
        flat, truth = out.permute(0, 2, 3, 1).reshape(-1, 3), y.reshape(-1)
        keep = (truth >= 0) & (truth < 255)
        flat, truth = flat[keep], truth[keep]
        said = flat.argmax(1)
        ious = [float(((said == c) & (truth == c)).sum() / ((said == c) | (truth == c)).sum())
                for c in range(3)]
        self.assertAlmostEqual(metrics["accuracy"], float((said == truth).float().mean()), 6)
        self.assertAlmostEqual(metrics["iou"], sum(ious) / 3, 6)
        self.assertEqual(baseline, {"rows": len(truth), "positions": True,
                                    "accuracy": int(truth.bincount().max()) / len(truth)})
        # Those sent are the answers of the places they say.
        at = floats(found["index"], "i")
        self.assertEqual((found["shape"], found["rows"]), ([2000, 3], len(truth)))
        self.assertEqual((sorted(set(at)), found["classes"]), (at, ["a", "b", "c"]))
        self.assertEqual(floats(found["y"]), truth[at].tolist())
        for a, b in zip(floats(found["outputs"]), flat.softmax(1)[at].reshape(-1).tolist()):
            self.assertAlmostEqual(a, b, 5)
        # The classes last, and arrays, say the same.
        for y2, out2 in [(y, out.permute(0, 2, 3, 1)), (y.numpy(), out.numpy()), (y[:, None], out)]:
            again, *rest = Predictions().of(y2, logits=out2, classes=["a", "b", "c"])
            self.assertEqual((again["index"], again["y"], rest), (found["index"], found["y"], [metrics, baseline]))

    def test_the_tokens_of_a_text_and_the_one_channel_of_a_sigmoid(self):
        import torch

        y = torch.tensor([[1, 0, -100], [2, 2, 1]])
        out = torch.nn.functional.one_hot(torch.tensor([[1, 1, 0], [2, 0, 1]]), 3).float() * 9
        found, metrics, baseline = Predictions().of(y, logits=out)
        self.assertEqual((found["shape"], metrics), ([5, 3], {"accuracy": 3 / 5}))
        self.assertEqual((floats(found["y"]), baseline["rows"]), ([1, 0, 2, 2, 1], 5))

        mask = torch.tensor([[[0.0, 1.0], [1.0, 1.0]]])
        probs = torch.tensor([[[[0.2, 0.9], [0.4, 0.8]]]])
        for labels in (mask, mask[:, None]):
            found, metrics, _ = Predictions().of(labels, probs=probs)
            self.assertEqual((found["shape"], floats(found["y"])), ([4, 1], [0, 1, 1, 1]))
            self.assertEqual(metrics, {"accuracy": 3 / 4, "iou": (1 / 2 + 2 / 3) / 2})

    def test_the_same_ones_however_they_come(self):
        import torch

        torch.manual_seed(1)
        out, y = torch.randn(40, 2, 64, 64), (torch.rand(40, 64, 64) < 0.004).long()
        whole = Positions("logits")
        whole.add(out, y)
        parts = Positions("logits")
        for i in range(0, 40, 7):
            parts.add(out[i:i + 7], y[i:i + 7])
        found, metrics, baseline = Predictions().of(whole)
        self.assertEqual(Predictions().of(parts), (found, metrics, baseline))
        # Enough of the rare class, and spread over the rows and the columns.
        self.assertGreater(sum(floats(found["y"])), 60)
        at = floats(found["index"], "i")
        columns = [0] * 64
        for i in at:
            columns[i % 64] += 1
        self.assertLess(max(columns), 2 * len(at) / 64)
        self.assertEqual(Predictions().of(y, logits=out, samples=50)[0]["shape"], [50, 2])

    def test_an_answer_of_nan_is_never_right(self):
        import torch

        out, y = torch.zeros(1, 3, 2, 2), torch.zeros(1, 2, 2).long()
        out[0, 2, 0, 0] = float("nan")
        for labels, logits in [(y, out), (y.numpy(), out.numpy())]:
            self.assertEqual(Predictions().of(labels, logits=logits)[1], {"accuracy": 0.75, "iou": 0.75})
        self.assertEqual(Predictions().of(y, logits=torch.full((1, 1, 2, 2), float("nan")))[1]["accuracy"], 0.0)
        rows = torch.tensor([[float("nan")] * 3, [1.0, 0.0, 0.0]])
        for logits in (rows, rows.numpy(), rows.tolist()):
            self.assertEqual(Predictions().of([0, 0], logits=logits)[1], {"accuracy": 0.5})
        self.assertEqual(Predictions().of([0, 0], logits=[float("nan"), -1.0])[1], {"accuracy": 0.5})

    def test_what_is_wrong_with_positions_is_said(self):
        import torch

        out = torch.zeros(2, 3, 4, 4)
        for words, y, of_them in [
            ("without their classes", torch.zeros(2, 4, 5).long(), out),
            ("label 7 out of the 3 classes", torch.full((2, 4, 4), 7), out),
            ("all of the labels are to be ignored", torch.full((2, 4, 4), 255), out),
            ("not whole", torch.full((2, 4, 4), 0.5), out),
            ("up to 1000", torch.zeros(2, 5).long(), torch.zeros(2, 5, 1200)),
        ]:
            with self.subTest(words), self.assertRaisesRegex(ValueError, words):
                of(y, logits=of_them)
        with self.assertWarnsRegex(RuntimeWarning, "inputs= are not sent"):
            of(torch.zeros(2, 4, 4).long(), logits=out, inputs=torch.zeros(2, 1, 4, 4))


class RunTest(unittest.TestCase):
    def test_the_accuracy_of_the_epoch(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "r.tycho")
            run = Run("r", path=path, git=False)
            run.start(epochs=3)
            run.predictions([0, 1, 1], probs=[0.1, 0.2, 0.9], inputs=[[1.0], [2.0], [3.0]])
            run.epoch(loss=1.0)
            run.predictions([0, 1, 1], probs=[0.1, 0.8, 0.9], inputs=[[1.0], [2.0], [3.0]])
            run.epoch(loss=1.0, val_accuracy=0.5)
            run.epoch(loss=1.0)
            run.done()
            frames, _ = read_frames(path, 0)
            evs = [decode(f)[1:] for f in frames][1:]
            sent = [(meta["epoch"], meta["predictions"]) for _, meta in evs if meta["type"] == "predictions"]
            self.assertEqual([e for e, _ in sent], [0, 1])
            self.assertEqual(sent[0][1]["inputs"]["shape"], [3, 1])
            self.assertNotIn("inputs", sent[1][1])
            epochs = [(m, meta) for m, meta in evs if meta["type"] == "epoch"]
            self.assertAlmostEqual(epochs[0][0]["validation_accuracy"], 2 / 3)
            self.assertEqual(epochs[1][0]["validation_accuracy"], 0.5)
            self.assertNotIn("validation_accuracy", epochs[2][0])
            self.assertEqual(epochs[0][1]["baseline"], {"rows": 3, "accuracy": 2 / 3})

    def test_the_scores_of_several_labels(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "r.tycho")
            run = Run("r", path=path, git=False)
            y, p = [[1, 0], [1, 1], [0, 0]], [[0.9, 0.1], [0.8, 0.7], [0.2, 0.3]]
            run.predictions(y, probs=p)
            run.epoch(loss=1.0)
            run.predictions(y, probs=p)
            run.epoch(loss=1.0, val_f1=0.5)
            run.done()
            frames, _ = read_frames(path, 0)
            epochs = [(m, meta) for m, meta in (decode(f)[1:] for f in frames[1:])
                      if meta["type"] == "epoch"]
            self.assertEqual(epochs[0][0]["validation_f1"], 1.0)
            self.assertEqual(epochs[0][0]["validation_average_precision"], 1.0)
            self.assertEqual(epochs[1][0]["validation_f1"], 0.5)
            self.assertNotIn("validation_accuracy", epochs[0][0])
            self.assertNotIn("baseline", epochs[0][1])


if __name__ == "__main__":
    unittest.main()
