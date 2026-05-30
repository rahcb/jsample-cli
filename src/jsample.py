"""Command line entry point for the JSONL sampler."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from sampler import (
    SamplerError,
    format_balance,
    label_balance,
    read_jsonl,
    sample_records,
    split_records,
    write_jsonl,
)


def build_parser():
    parser = argparse.ArgumentParser(
        prog="jsample",
        description="Sample JSONL records with a fixed seed and report label balance.",
    )
    parser.add_argument("input", type=Path, help="source .jsonl file")
    parser.add_argument("--n", type=int, default=100, help="records to sample (default: 100)")
    parser.add_argument("--seed", type=int, default=0, help="random seed (default: 0)")
    parser.add_argument("--label-key", default="label", help="field used for balance counts")
    parser.add_argument("--out", type=Path, default=None, help="write the sample to this file")
    parser.add_argument("--split-dir", type=Path, default=None, help="write train/valid/test files here")
    parser.add_argument("--valid-ratio", type=float, default=0.1, help="validation share (default: 0.1)")
    parser.add_argument("--test-ratio", type=float, default=0.1, help="test share (default: 0.1)")
    return parser


def run(args):
    try:
        records = list(read_jsonl(args.input))
    except OSError as exc:
        print(f"jsample: cannot read {args.input}: {exc.strerror}", file=sys.stderr)
        return 2
    except SamplerError as exc:
        print(f"jsample: {args.input}: {exc}", file=sys.stderr)
        return 2

    if not records:
        print("jsample: input has no records", file=sys.stderr)
        return 2

    sample = sample_records(records, args.n, args.seed)
    print(f"read {len(records)} records, sampled {len(sample)} (seed {args.seed})")
    for line in format_balance(label_balance(sample, args.label_key)):
        print(line)

    if args.out is not None:
        write_jsonl(args.out, sample)
        print(f"wrote {len(sample)} records to {args.out}")

    if args.split_dir is not None:
        try:
            splits = split_records(sample, args.valid_ratio, args.test_ratio, args.seed)
        except ValueError as exc:
            print(f"jsample: {exc}", file=sys.stderr)
            return 2
        for name in ("train", "valid", "test"):
            target = write_jsonl(args.split_dir / f"{name}.jsonl", splits[name])
            print(f"{name}: {len(splits[name])} records -> {target}")

    return 0


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.n < 0:
        parser.error("--n must be non-negative")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
