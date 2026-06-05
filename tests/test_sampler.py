import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sampler import (  # noqa: E402
    SamplerError,
    format_balance,
    label_balance,
    read_jsonl,
    sample_records,
    split_records,
    write_jsonl,
)


def rows(count):
    return [{"id": index, "label": "even" if index % 2 == 0 else "odd"} for index in range(count)]


class ReadWriteTest(unittest.TestCase):
    def test_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.jsonl"
            write_jsonl(path, rows(3))
            self.assertEqual(len(list(read_jsonl(path))), 3)

    def test_blank_lines_are_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.jsonl"
            path.write_text('{"id": 1}\n\n{"id": 2}\n', encoding="utf-8")
            self.assertEqual([r["id"] for r in read_jsonl(path)], [1, 2])

    def test_bad_line_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.jsonl"
            path.write_text("not json\n", encoding="utf-8")
            with self.assertRaises(SamplerError):
                list(read_jsonl(path))


class SampleTest(unittest.TestCase):
    def test_sample_size_is_capped(self):
        self.assertEqual(len(sample_records(rows(10), 4, seed=7)), 4)

    def test_same_seed_same_sample(self):
        first = sample_records(rows(50), 10, seed=42)
        second = sample_records(rows(50), 10, seed=42)
        self.assertEqual(first, second)

    def test_negative_n_rejected(self):
        with self.assertRaises(ValueError):
            sample_records(rows(5), -1)


class SplitTest(unittest.TestCase):
    def test_parts_cover_everything(self):
        splits = split_records(rows(40), 0.25, 0.25, seed=3)
        self.assertEqual(len(splits["valid"]), 10)
        self.assertEqual(len(splits["test"]), 10)
        self.assertEqual(len(splits["train"]), 20)

    def test_ratios_must_sum_below_one(self):
        with self.assertRaises(ValueError):
            split_records(rows(10), 0.6, 0.6)


class BalanceTest(unittest.TestCase):
    def test_counts_sorted_by_frequency(self):
        counts = label_balance(rows(5))
        self.assertEqual(counts[0], ("even", 3))
        self.assertEqual(counts[1], ("odd", 2))

    def test_missing_label_is_reported(self):
        self.assertEqual(label_balance([{"id": 1}]), [("<missing>", 1)])

    def test_format_handles_empty_input(self):
        self.assertEqual(format_balance([]), ["no records"])


if __name__ == "__main__":
    unittest.main()
