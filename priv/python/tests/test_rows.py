"""The rows of an evaluation, out of its batches or of its dataset."""

import os
import sys
import unittest
import warnings
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from tycho import rows  # noqa: E402

try:
    import torch
except ImportError:
    torch = None


class Words:
    """A tokenizer: 0 is the padding."""

    def batch_decode(self, ids, skip_special_tokens=False):
        return [" ".join("w%d" % i for i in row if i or not skip_special_tokens) for row in ids]


@unittest.skipIf(torch is None, "torch is not installed")
class BatchTest(unittest.TestCase):
    def test_the_inputs_of_a_batch(self):
        x, y, ids = torch.rand(2, 3), torch.tensor([0, 1]), torch.tensor([[5, 6, 0], [7, 0, 0]])
        for batch in ((x, y), [x, y, y], {"x": x, "labels": y}, {"image": x, "id": y}, ({"x": x}, y)):
            self.assertIs(rows.of_batch(batch), x)
        self.assertEqual(rows.of_batch((("a", "b"), y)), ["a", "b"])
        self.assertEqual(rows.of_batch({"text": ["a", "b"], "x": x}), ["a", "b"])
        # Tokens are read back, or are nothing to show.
        for batch in ((ids, y), {"input_ids": ids, "attention_mask": ids}):
            self.assertEqual(rows.of_batch(batch, Words()), ["w5 w6", "w7"])
            self.assertIsNone(rows.of_batch(batch))
        for batch in (x, {"other": x}, {}, None, (x,)):
            self.assertIsNone(rows.of_batch(batch))

    def test_the_rows_of_a_dataset(self):
        of = rows.of_items
        ids = [{"input_ids": [5, 0]}, {"input_ids": torch.tensor([6])}]
        self.assertEqual(of(ids, Words())[0], ["w5", "w6"])
        self.assertRegex(of(ids)[1], "tokenizer")
        two = [{"a": "x", "b": "y", "idx": 1}]
        self.assertEqual(of(two), (["a: x\nb: y"], None))
        self.assertEqual(of([dict(two[0], input_ids=[5])], Words()), (["w5"], None))
        images = [rows.light({"pixel_values": torch.rand(3, 224, 224)}) for _ in range(2)]
        self.assertEqual(of(images)[0].shape, (2, 3, 112, 112))
        self.assertRegex(of([{"age": 3}])[1], "no text, tokens or images in .'age'")

    def test_the_tokenizer(self):
        class Owner:
            tokenizer = Words()

        self.assertIsInstance(rows.tokenizer(None, object(), Owner()), Words)
        self.assertIsNone(rows.tokenizer(None, object()))


@unittest.skipIf(torch is None, "torch is not installed")
class KeptTest(unittest.TestCase):
    def evaluate(self, kept, x, size=4):
        for part in torch.split(x, size):
            kept.add(lambda part=part: part, len(part))
        kept.end()

    def test_all_until_it_is_known_which(self):
        x, kept = torch.rand(10, 3), rows.Kept()
        self.evaluate(kept, x)
        self.assertTrue(torch.equal(kept.rows([0, 5, 9]), x[[0, 5, 9]]))
        self.evaluate(kept, x)
        self.assertEqual(kept.parts, [])  # once
        self.assertIsNone(kept.rows([0, 5, 9]))

        kept = rows.Kept()
        kept.add(["a", "b"], 2)
        kept.add(["c"], 1)
        kept.end()
        self.assertEqual(kept.rows([0, 2]), ["a", "c"])

    def test_too_large_to_keep(self):
        x, kept = torch.rand(10, 3), rows.Kept()
        with mock.patch.object(rows, "_BYTES", 60):
            self.evaluate(kept, x)
            self.assertEqual(kept.parts, [])
            self.assertIsNone(kept.rows([0, 5, 9]))
            self.evaluate(kept, x)
        self.assertTrue(torch.equal(kept.rows([0, 5, 9]), x[[0, 5, 9]]))

    def test_images_are_kept_small(self):
        kept = rows.Kept()
        for x in (torch.rand(2, 3, 224, 224), torch.rand(2, 224, 224, 3).numpy()):
            kept = rows.Kept()
            kept.add(x, 2)
            kept.end()
            found = kept.rows([1])
            self.assertEqual(sorted(found.shape), [1, 3, 112, 112])
            self.assertEqual(float(found[0, 0, 0, 1 if found.shape[3] == 3 else 0]),
                             float(x[1, 0, 0, 1 if x.shape[3] == 3 else 0]))

    def test_not_found(self):
        kept = rows.Kept()
        with self.assertWarnsRegex(RuntimeWarning, "no inputs found in the batch"):
            kept.add(lambda: None, 2)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            kept.add(lambda: None, 2)  # said once
        kept.end()
        self.assertIsNone(kept.rows([0]))
        with self.assertWarnsRegex(RuntimeWarning, "3 inputs for 2 labels"):
            rows.Kept().add(["a", "b", "c"], 2)


if __name__ == "__main__":
    unittest.main()
