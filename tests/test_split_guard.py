import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sampler import split_records  # noqa: E402


class SplitGuardTest(unittest.TestCase):
    def test_ratios_at_one_are_rejected(self):
        with self.assertRaises(ValueError):
            split_records([{"id": 1}], 0.5, 0.5)

    def test_negative_ratio_is_rejected(self):
        with self.assertRaises(ValueError):
            split_records([{"id": 1}], -0.1, 0.1)

    def test_zero_ratios_keep_everything_in_train(self):
        splits = split_records([{"id": 1}, {"id": 2}], 0.0, 0.0)
        self.assertEqual(len(splits["train"]), 2)
        self.assertEqual(splits["valid"], [])


if __name__ == "__main__":
    unittest.main()
