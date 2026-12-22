"""The learning-rate range test."""

import os
import sys

# The package next to this folder, from wherever the tests are run.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import importlib.util
import math
import random
import tempfile
import unittest
import xml.dom.minidom

import tycho
from tycho import LRRange, find_lr

HAS_TORCH = importlib.util.find_spec("torch") is not None


def curve(explodes=True, falls=True, noise=0.02, steps=100):
    """The loss of a test: flat, falling from 1e-3, exploding above 1."""
    rng = random.Random(0)
    out = []
    for i in range(steps):
        at = -6 + 7 * i / (steps - 1)
        loss = 1 - (0.8 / (1 + math.exp(-3 * (at + 2))) if falls else 0)
        loss += 5 * max(0, at) ** 2 if explodes else 0
        out.append((10 ** at, loss + rng.gauss(0, noise)))
    return out


class ReadTest(unittest.TestCase):
    def test_a_tenth_of_the_rate_of_the_lowest_loss(self):
        r = LRRange(curve())
        self.assertTrue(r.clear)
        self.assertFalse(r.lowest_at_end)
        self.assertTrue(0.01 < r.suggestion < 0.15, r)
        self.assertTrue(1e-3 < r.steepest < 0.1, r)
        self.assertIn("Suggested learning rate: %.1e, a tenth" % r.suggestion, str(r))

    def test_what_is_wrong_with_it_is_said(self):
        falling = [(r, 5 - math.log10(r)) for r, _ in curve()]
        self.assertIn("may diverge", str(LRRange(falling)))
        flat = LRRange(curve(falls=False, noise=0.3))
        self.assertFalse(flat.clear)
        self.assertIn("No clear suggestion", str(flat))
        empty = LRRange([(0.1, float("nan"))])
        self.assertEqual((empty.suggestion, empty.steepest, empty.points), (None, None, []))
        self.assertIn("No suggestion", str(empty))

    def test_points_in_any_order(self):
        points = curve()
        self.assertEqual(LRRange(points[::-1]).suggestion, LRRange(points).suggestion)

    def test_the_chart(self):
        below = [(r, v - 3) for r, v in curve()]
        for points in (curve(), curve(explodes=False), curve(falls=False), below, [],
                       curve()[:1], curve()[:2], [(0.1, 0.0), (0.2, 0.0)]):
            r = LRRange(points)
            xml.dom.minidom.parseString(r.svg())
            self.assertNotIn("nan", r.svg())
            self.assertIn("<svg", r._repr_html_())
        folder = tempfile.mkdtemp()
        page, image = (LRRange(curve()).save(os.path.join(folder, f)) for f in ("a.html", "a.svg"))
        with open(page, encoding="utf-8") as f:
            self.assertIn("suggested", f.read())
        self.assertEqual(xml.dom.minidom.parse(image).documentElement.tagName, "svg")


@unittest.skipUnless(HAS_TORCH, "needs torch")
class FindTest(unittest.TestCase):
    def setUp(self):
        import torch

        self.torch = torch
        torch.manual_seed(0)
        x = torch.randn(640, 8)
        y = (x[:, :1] * x[:, 1:2] + x[:, 2:3]).tanh()
        self.batches = list(zip(x.split(64), y.split(64)))
        self.model = torch.nn.Sequential(torch.nn.Linear(8, 32), torch.nn.BatchNorm1d(32),
                                         torch.nn.Dropout(0.1), torch.nn.ReLU(),
                                         torch.nn.Linear(32, 1))

    def loss(self, batch):
        return ((self.model(batch[0]) - batch[1]) ** 2).mean()

    def step(self, optimizer):
        optimizer.zero_grad()
        value = self.loss(self.batches[0])
        value.backward()
        optimizer.step()
        return value.item()

    def test_the_training_after_it_is_the_one_there_would_have_been(self):
        import copy

        torch = self.torch
        for make in (lambda p: torch.optim.Adam(p, 1e-3),
                     lambda p: torch.optim.SGD(p, 0.01, momentum=0.9)):
            optimizer = make(self.model.parameters())
            for _ in range(3):
                self.step(optimizer)
            self.model[1].eval()  # frozen, as in fine-tuning
            modes = [m.training for m in self.model.modules()]
            kept = copy.deepcopy((self.model.state_dict(), optimizer.state_dict()))
            generator = torch.get_rng_state()

            result = find_lr(self.model, optimizer, self.loss, self.batches)

            self.assertTrue(result.clear, result)
            self.assertIsNotNone(result.suggestion)
            self.assertTrue(10 < len(result.points) <= 100)
            self.assertEqual([m.training for m in self.model.modules()], modes)
            self.assertEqual(optimizer.param_groups[0]["lr"], kept[1]["param_groups"][0]["lr"])
            self.assertTrue(torch.equal(torch.get_rng_state(), generator))
            self.assertTrue(all(p.grad is None for p in self.model.parameters()))
            for name, value in self.model.state_dict().items():
                self.assertTrue(torch.equal(value, kept[0][name]), name)
            after = [self.step(optimizer) for _ in range(5)]

            self.model.load_state_dict(kept[0])
            optimizer.load_state_dict(kept[1])
            torch.set_rng_state(generator)
            self.assertEqual(after, [self.step(optimizer) for _ in range(5)])

    def test_groups_keep_their_proportion_and_a_rate_that_is_a_tensor_is_kept(self):
        torch = self.torch
        optimizer = torch.optim.SGD([{"params": self.model[0].parameters()},
                                     {"params": self.model[4].parameters(), "lr": 0.01}], lr=0.1)
        seen = []

        def loss(batch):
            seen.append([g["lr"] for g in optimizer.param_groups])
            return self.loss(batch)

        find_lr(self.model, optimizer, loss, self.batches, low=1e-4, high=1e-2, steps=20)
        for a, b in seen:
            self.assertAlmostEqual(a / b, 10)
        self.assertAlmostEqual(seen[0][0], 1e-4)
        self.assertAlmostEqual(seen[-1][0], 1e-2)

        rate = torch.tensor(0.003)
        adam = torch.optim.Adam(self.model.parameters(), lr=rate, capturable=False, foreach=False)
        find_lr(self.model, adam, self.loss, self.batches, steps=20)
        self.assertAlmostEqual(float(adam.param_groups[0]["lr"]), 0.003)

    def test_a_loss_that_explodes_ends_it(self):
        torch = self.torch
        w = torch.nn.Module()
        w.w = torch.nn.Parameter(torch.zeros(1))
        optimizer = torch.optim.SGD(w.parameters(), 0.1)
        # Up at step 40, down again by chance at the end.
        losses = [1.0 + 0.01 * (i % 3) for i in range(40)] + [90.0] * 58 + [0.1] * 2
        result = find_lr(w, optimizer, lambda v: w.w.sum() * 0 + v, losses)
        self.assertTrue(40 < len(result.points) < 50, len(result.points))
        # Not a number: it ends there, with what it had.
        result = find_lr(w, optimizer, lambda v: w.w.sum() * 0 + v, [1.0] * 30 + [float("nan")] * 70)
        self.assertEqual(len(result.points), 30)

    def test_what_it_cannot_use_is_said_and_everything_is_put_back(self):
        torch = self.torch
        optimizer = torch.optim.SGD(self.model.parameters(), 0.1)
        self.model.eval()

        def call(**given):
            args = dict(model=self.model, optimizer=optimizer, loss=self.loss,
                        batches=self.batches)
            args.update(given)
            return find_lr(**args)

        for given, error, says in (
                ({"model": 3}, TypeError, "model: a PyTorch module"),
                ({"optimizer": 0.1}, TypeError, "optimizer: a PyTorch optimizer"),
                ({"loss": 3}, TypeError, "loss: a function of a batch"),
                ({"loss": lambda b: 1.0}, TypeError, "as a tensor"),
                ({"loss": lambda b: self.loss(b) * float("nan")}, ValueError, "nan from the first"),
                ({"batches": []}, ValueError, "has no batches"),
                ({"batches": iter(self.batches)}, ValueError, "gives them only once"),
                ({"low": 1, "high": 0.1}, ValueError, "0 < low < high"),
                ({"low": "a"}, ValueError, "low: a number"),
                ({"steps": 3}, ValueError, "steps: 10 or more"),
                ({"stop_factor": 1}, ValueError, "above 1")):
            with self.subTest(says=says), self.assertRaisesRegex(error, says):
                call(**given)
            self.assertEqual(optimizer.param_groups[0]["lr"], 0.1)
            self.assertFalse(self.model.training)

    def test_it_is_exported(self):
        self.assertIn("find_lr", tycho.__all__)


if __name__ == "__main__":
    unittest.main()
