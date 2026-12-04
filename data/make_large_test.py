"""Build a larger held-out test set from the unused part of sql-create-context.

``prepare_data.py`` fixes a 300-example test set and a 4,000-example training
pool.  This script takes the next N examples from the same deterministic
shuffle, excluding every source index already used by train/validation/test.
The result is disjoint from the original splits and comes from the same
distribution.

Run (activate .venv-train first):
    python data/make_large_test.py --size 1000
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.prepare_data import (  # noqa: E402
    fingerprint_test_set,
    format_record,
    load_examples,
    write_jsonl,
)

DEFAULT_OUTPUT = ROOT / "data" / "processed" / "test_large.jsonl"


def _read_source_indices(path: Path) -> set[int]:
    """Return ``source_index`` values from one JSONL split."""
    indices: set[int] = set()
    if not path.exists():
        return indices
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                indices.add(int(json.loads(line)["source_index"]))
    return indices


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Create a larger held-out test set.")
    parser.add_argument("--size", type=int, default=1000, help="Number of examples to write")
    parser.add_argument("--seed", type=int, default=42, help="Shuffle seed used by prepare_data")
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT),
        help="Destination JSONL (default: data/processed/test_large.jsonl)",
    )
    args = parser.parse_args(argv)

    if args.size <= 0:
        raise SystemExit("--size must be > 0")

    processed = ROOT / "data" / "processed"
    split_names = ("train", "validation", "test")
    used: set[int] = set()
    for name in split_names:
        used.update(_read_source_indices(processed / f"{name}.jsonl"))

    examples = load_examples()
    order = list(range(len(examples)))
    random.Random(args.seed).shuffle(order)

    remaining = [index for index in order if index not in used]
    if len(remaining) < args.size:
        raise SystemExit(
            f"only {len(remaining)} unused examples available; requested {args.size}"
        )

    selected = remaining[: args.size]
    overlap = used.intersection(selected)
    if overlap:
        raise SystemExit(f"selected indices overlap existing splits: {sorted(overlap)[:10]}")

    records = [format_record(examples[index], "test") for index in selected]
    output_path = Path(args.output).expanduser().resolve()
    written = write_jsonl(output_path, records)

    info = {
        "source": "b-mc2/sql-create-context",
        "seed": args.seed,
        "size": written,
        "dataset_size": len(examples),
        "excluded_splits": {
            name: len(_read_source_indices(processed / f"{name}.jsonl"))
            for name in split_names
        },
        "output": str(output_path.relative_to(ROOT))
        if output_path.is_relative_to(ROOT)
        else str(output_path),
        "fingerprint": fingerprint_test_set(records),
        "created_utc": datetime.now(UTC).isoformat(),
        "first_source_indices": [int(record["source_index"]) for record in records[:10]],
    }
    info_path = output_path.with_suffix(".info.json")
    info_path.write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"[large-test] wrote {written:,} examples to {output_path}")
    print(f"[large-test] info: {info_path}")
    print(f"[large-test] first source indices: {info['first_source_indices']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
