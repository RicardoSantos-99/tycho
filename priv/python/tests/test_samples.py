"""What a model generates, as a run sends it."""

import os
import sys

# The package next to this folder, from wherever the tests are run.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import importlib.util
import tempfile
import time
import unittest
import warnings

from tycho import Run
from tycho.etf import decode, read_frames
from tycho.samples import Samples

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_NUMPY = importlib.util.find_spec("numpy") is not None
HAS_PIL = importlib.util.find_spec("PIL") is not None


def events(path):
    return [(e[1], e[2]) for e in map(decode, read_frames(path, 0)[0]) if len(e) == 3]


class Trained(unittest.TestCase):
    def setUp(self):
        self.path = os.path.join(tempfile.mkdtemp(), "s.tycho")

    def run_(self, **kwargs):
        return Run("s", path=self.path, git=False, **kwargs)

    def sent(self, kind="samples"):
        return [meta for _, meta in events(self.path) if meta.get("type") == kind]


class TextsTest(Trained):
    def test_texts_with_what_they_answer(self):
        s = Samples()
        self.assertEqual(s.of("one"), {"texts": ["one"]})
        self.assertEqual(s.of(["a", 2], inputs=["x", "y"], expected=["a", "b"]),
                         {"texts": ["a", "2"], "inputs": ["x", "y"], "expected": ["a", "b"]})
        self.assertEqual([len(t) for t in s.of(["x" * 5000] * 100)["texts"]], [2000] * 64)

    def test_what_does_not_fit_is_told_and_the_training_goes_on(self):
        run = self.run_()
        for given in ((["a"], ["x", "y"]), ([], None), ({"a": "b"}, None)):
            with self.assertWarnsRegex(RuntimeWarning, "these samples are not shown"):
                run.samples(*given)
        self.assertTrue(run.step(1.0))
        run.done()
        self.assertEqual(self.sent(), [])

    def test_the_epoch_they_are_of(self):
        run = self.run_(every=1)
        run.samples("before")
        run.step(1.0)
        run.samples("within")
        run.epoch()
        run.samples("after the first")
        run.step(1.0)
        run.samples("in the second")
        run.done()
        self.assertEqual([(m["epoch"], m["step"], m["samples"]["texts"][0]) for m in self.sent()],
                         [(None, 0, "before"), (0, 1, "within"), (0, 1, "after the first"),
                          (1, 2, "in the second")])

    def test_making_them_is_no_part_of_a_step(self):
        run = self.run_(every=1).start()
        time.sleep(0.05)
        run.samples("slow")
        run.step(1.0)
        time.sleep(0.05)
        run.samples("slow")
        run.step(1.0)
        run.epoch()
        run.done()
        timing = self.sent("epoch")[0]["timing"]
        self.assertGreater(timing["rest"], 0.09)
        self.assertLess(timing["first_step"] + timing["compute"], 0.04)


class StepMetricsTest(Trained):
    def test_an_epoch_has_the_mean_of_every_metric_of_its_steps(self):
        run = self.run_(every=2)
        for d, g in ((1.0, 4.0), (2.0, 5.0), (3.0, 9.0)):
            run.step(d_loss=d, g_loss=g, lr=0.1)
        run.epoch()
        run.step(d_loss=7.0, g_loss=1.0)
        run.epoch(g_loss=0.5)
        run.done()
        epochs = [m for m, meta in events(self.path) if meta.get("type") == "epoch"]
        self.assertEqual(epochs, [{"d_loss": 2.0, "g_loss": 6.0}, {"d_loss": 7.0, "g_loss": 0.5}])

    def test_waiting_for_them_is_part_of_the_step(self):
        class Slow:
            """A number that a GPU still has to compute."""

            def item(self):
                time.sleep(0.03)
                return 1.0

        run = self.run_(every=1)
        for _ in range(3):
            run.step(d_loss=Slow())
        run.epoch()
        run.done()
        timing = self.sent("epoch")[0]["timing"]
        self.assertGreater(timing["compute"], 0.055)
        self.assertLess(timing["overhead"], 0.02)


@unittest.skipUnless(HAS_NUMPY, "needs numpy")
class ImagesTest(Trained):
    def images(self, *args):
        import numpy as np

        return np.random.default_rng(0).random(args).astype("float32")

    def test_every_layout(self):
        x = self.images(5, 6, 4, 3)
        want = Samples().of(x)
        self.assertEqual((want["images"]["shape"], want["fixed"], want["distinct"]),
                         ([5, 6, 4, 3], [0, 1], 5))
        self.assertEqual(want["images"]["data"], (x * 255).round().astype("uint8").tobytes())
        self.assertEqual(Samples().of(x.transpose(0, 3, 1, 2)), want)
        self.assertEqual(Samples().of(list(x)), want)
        gray = Samples().of(x[..., 0])
        self.assertEqual(gray["images"]["shape"], [5, 6, 4, 1])
        with self.assertRaisesRegex(ValueError, "with 1 or 3 channels"):
            Samples().of(self.images(5, 7, 8, 8))
        with self.assertRaisesRegex(ValueError, "NaN"):
            Samples().of(x * float("nan"))
        with self.assertRaisesRegex(ValueError, "different sizes"):
            Samples().of([x[0], x[1][:3]])

    def test_the_scale_of_the_first_times_is_kept(self):
        s, x = Samples(), self.images(3, 8, 8)
        self.assertEqual(s.of(x * 2 - 1)["fixed"], [-1, 1])
        found = s.of(x)
        self.assertEqual(found["fixed"], [-1, 1])
        self.assertGreaterEqual(min(found["images"]["data"]), 127)
        self.assertEqual(s.of((x * 255).astype("uint8"))["fixed"], [0, 255])
        self.assertIsNone(s.of(x * 9)["fixed"])

    def test_large_ones_are_made_smaller_and_only_some_go(self):
        found = Samples().of(self.images(100, 256, 256, 3))
        n, h, w, c = found["images"]["shape"]
        self.assertEqual((n, h, w, c), (64, 42, 42, 3))
        self.assertLess(len(found["images"]["data"]), 500_000)

    def test_how_many_are_different(self):
        import numpy as np

        x = self.images(10, 8, 8)
        self.assertEqual(Samples().of(x)["distinct"], 10)
        same = np.repeat(x[:1], 10, axis=0)
        self.assertEqual(Samples().of(same)["distinct"], 1)
        self.assertEqual(Samples().of(same * 0.98 + x * 0.02)["distinct"], 1)
        same[7:] = x[7:]
        self.assertEqual(Samples().of(same)["distinct"], 4)
        self.assertEqual(Samples().of(np.zeros((10, 8, 8)))["distinct"], 1)

    @unittest.skipUnless(HAS_PIL, "needs Pillow")
    def test_images_of_pil(self):
        from PIL import Image

        x = (self.images(3, 6, 4, 3) * 255).astype("uint8")
        found = Samples().of([Image.fromarray(i) for i in x])
        self.assertEqual(found["images"], {"shape": [3, 6, 4, 3], "type": "u8", "data": x.tobytes()})
        self.assertEqual(Samples().of(Image.fromarray(x[0]))["images"]["shape"], [1, 6, 4, 3])

    @unittest.skipUnless(HAS_TORCH, "needs torch")
    def test_tensors_that_learn(self):
        import torch

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            for kind in (torch.float32, torch.bfloat16, torch.float16):
                x = torch.rand(4, 1, 8, 8, dtype=kind).requires_grad_()
                self.assertEqual(Samples().of(x)["images"]["shape"], [4, 8, 8, 1])


if __name__ == "__main__":
    unittest.main()
