"""Deterministic sampling, splitting, and label statistics for JSONL files."""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path


class SamplerError(Exception):
    """Raised when an input line cannot be read as a JSON object."""


def read_jsonl(path):
    """Yield one record per non-blank line of a JSONL file."""
    with Path(path).open("r", encoding="utf-8") as handle:
        for number, raw in enumerate(handle, start=1):
            text = raw.strip()
            if not text:
                continue
            try:
                record = json.loads(text)
            except json.JSONDecodeError as exc:
                raise SamplerError(f"line {number}: invalid JSON ({exc.msg})") from exc
            if not isinstance(record, dict):
                raise SamplerError(f"line {number}: expected a JSON object")
            yield record


def write_jsonl(path, records):
    """Write records to path, one compact JSON object per line."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True))
            handle.write("\n")
    return target


def label_of(record, key="label"):
    """Return the label of a record as a string, using a sentinel when absent."""
    return str(record.get(key, "<missing>"))


def sample_records(records, n, seed=0):
    """Return up to n records picked by reservoir sampling with a fixed seed."""
    if n < 0:
        raise ValueError("n must be non-negative")
    rng = random.Random(seed)
    reservoir = []
    for index, record in enumerate(records):
        if index < n:
            reservoir.append(record)
            continue
        pick = rng.randint(0, index)
        if pick < n:
            reservoir[pick] = record
    return reservoir


def split_records(records, valid_ratio=0.1, test_ratio=0.1, seed=0):
    """Shuffle records with seed and cut them into train, valid, and test parts."""
    if valid_ratio < 0 or test_ratio < 0:
        raise ValueError("split ratios must be non-negative")
    if valid_ratio + test_ratio >= 1:
        raise ValueError("split ratios must sum below 1")
    shuffled = list(records)
    random.Random(seed).shuffle(shuffled)
    total = len(shuffled)
    valid_end = int(total * valid_ratio)
    test_end = valid_end + int(total * test_ratio)
    return {
        "valid": shuffled[:valid_end],
        "test": shuffled[valid_end:test_end],
        "train": shuffled[test_end:],
    }


def label_balance(records, key="label"):
    """Count records per label, most frequent first."""
    counts = Counter(label_of(record, key) for record in records)
    return counts.most_common()


def format_balance(counts, total=None):
    """Render label counts as aligned text lines with a share bar."""
    if total is None:
        total = sum(count for _, count in counts)
    if not total:
        return ["no records"]
    lines = []
    for label, count in counts:
        share = count / total
        bar = "#" * max(1, round(share * 24))
        lines.append(f"{label:<16} {count:>6} {share:6.2%} {bar}")
    return lines
