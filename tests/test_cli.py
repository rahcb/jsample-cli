import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import jsample  # noqa: E402


def write_fixture(directory, count=20):
    path = Path(directory) / "data.jsonl"
    lines = []
    for index in range(count):
        label = "cat" if index % 4 else "dog"
        lines.append('{"id": %d, "label": "%s"}' % (index, label))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


class ParserTest(unittest.TestCase):
    def test_defaults(self):
        args = jsample.build_parser().parse_args(["data.jsonl"])
        self.assertEqual(args.n, 100)
        self.assertEqual(args.seed, 0)
        self.assertIsNone(args.out)


class RunTest(unittest.TestCase):
    def test_sample_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = write_fixture(tmp)
            buffer = io.StringIO()
            with redirect_stdout(buffer):
                code = jsample.main([str(source), "--n", "8", "--seed", "42"])
            self.assertEqual(code, 0)
            self.assertIn("sampled 8", buffer.getvalue())

    def test_split_files_written(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = write_fixture(tmp)
            out_dir = Path(tmp) / "splits"
            with redirect_stdout(io.StringIO()):
                code = jsample.main(
                    [str(source), "--n", "20", "--seed", "1", "--split-dir", str(out_dir)]
                )
            self.assertEqual(code, 0)
            for name in ("train", "valid", "test"):
                self.assertTrue((out_dir / f"{name}.jsonl").exists())

    def test_missing_file_exits_two(self):
        with tempfile.TemporaryDirectory() as tmp:
            with redirect_stdout(io.StringIO()):
                code = jsample.main([str(Path(tmp) / "absent.jsonl")])
            self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
