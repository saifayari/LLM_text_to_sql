"""Build chat-formatted train / validation / test splits for QLoRA fine-tuning.

Source: ``b-mc2/sql-create-context`` (question, context=CREATE TABLE statements,
answer=SQL).  The split is deterministic and the 300-example test set is written
once to ``data/processed/test.jsonl``; later runs re-use it and exclude its
source indices from training.

Run (activate .venv-train first):
    python data/prepare_data.py --config config/train.yaml
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

# Make ``app_core`` importable when the script is run as ``python data/prepare_data.py``.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app_core.prompts import SYSTEM_PROMPT, messages_to_chatml, training_messages

DATASET_NAME = "b-mc2/sql-create-context"
DEFAULT_CONFIG = ROOT / "config" / "train.yaml"


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML config file (returns an empty dict for an empty file)."""
    import yaml

    config_path = Path(path)
    if not config_path.is_absolute() and not config_path.exists():
        config_path = ROOT / config_path
    with config_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"config {config_path} must contain a YAML mapping")
    return data


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read a JSONL file into a list of dictionaries."""
    records: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object")
            records.append(record)
    return records


def write_jsonl(path: str | Path, records: Iterable[dict[str, Any]]) -> int:
    """Write dictionaries as JSONL, creating parent directories as needed."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with output.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    return count


def _normalise_example(row: dict[str, Any], source_index: int) -> dict[str, Any] | None:
    question = str(row.get("question") or "").strip()
    context = str(row.get("context") or "").strip()
    answer = str(row.get("answer") or "").strip()
    if not question or not context or not answer:
        return None
    return {
        "source_index": source_index,
        "question": question,
        "context": context,
        "answer": answer,
    }


def load_local_examples(path: str | Path) -> list[dict[str, Any]]:
    """Load an offline JSON array or JSONL file with question/context/answer."""
    local_path = Path(path)
    if local_path.suffix.lower() == ".jsonl":
        raw_rows = read_jsonl(local_path)
    else:
        with local_path.open("r", encoding="utf-8") as handle:
            raw_rows = json.load(handle)
        if not isinstance(raw_rows, list):
            raise ValueError(f"{local_path} must contain a JSON array")

    examples: list[dict[str, Any]] = []
    for index, row in enumerate(raw_rows):
        if not isinstance(row, dict):
            continue
        example = _normalise_example(row, index)
        if example is not None:
            examples.append(example)
    if not examples:
        raise ValueError(f"no valid question/context/answer rows in {local_path}")
    return examples


def load_examples(
    dataset_name: str = DATASET_NAME,
    local_file: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Load and normalise the public dataset (or a local offline file)."""
    if local_file:
        return load_local_examples(local_file)

    from datasets import load_dataset

    dataset = load_dataset(dataset_name, split="train")
    examples: list[dict[str, Any]] = []
    for index, row in enumerate(dataset):
        example = _normalise_example(dict(row), index)
        if example is not None:
            examples.append(example)
    if not examples:
        raise ValueError(f"dataset {dataset_name!r} produced no usable examples")
    return examples


def make_splits(
    examples: Sequence[dict[str, Any]],
    train_size: int = 4000,
    val_ratio: float = 0.05,
    test_size: int = 300,
    seed: int = 42,
    fixed_test_indices: Iterable[int] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Create disjoint train/validation/test splits.

    ``train_size`` is the size of the training *pool*; ``val_ratio`` is carved
    out of that pool.  With the defaults this yields 3,800 train and 200
    validation examples.

    When ``fixed_test_indices`` is given (a previously saved test set), those
    examples are used as-is and excluded from the pool.
    """
    if train_size <= 0:
        raise ValueError("train_size must be > 0")
    if test_size <= 0:
        raise ValueError("test_size must be > 0")
    if not 0.0 <= val_ratio < 1.0:
        raise ValueError("val_ratio must be in [0, 1)")

    order = list(range(len(examples)))
    random.Random(seed).shuffle(order)

    if fixed_test_indices is not None:
        fixed = {int(index) for index in fixed_test_indices}
        unknown = fixed.difference(order)
        if unknown:
            sample = sorted(unknown)[:5]
            raise ValueError(f"fixed test indices not present in dataset: {sample}")
        test_indices = sorted(fixed)
        remaining = [index for index in order if index not in fixed]
    else:
        if len(order) < test_size:
            raise ValueError(f"dataset has {len(order)} rows, need {test_size} for test")
        test_indices = order[:test_size]
        remaining = order[test_size:]

    if len(remaining) < train_size:
        raise ValueError(
            f"not enough examples for train pool: need {train_size}, have {len(remaining)}"
        )

    pool = remaining[:train_size]
    val_count = min(
        max(1, round(train_size * val_ratio)) if val_ratio > 0 else 0,
        len(pool) - 1,
    )
    random.Random(seed + 1).shuffle(pool)
    val_indices = pool[:val_count]
    train_indices = pool[val_count:]

    return {
        "train": [examples[index] for index in sorted(train_indices)],
        "validation": [examples[index] for index in sorted(val_indices)],
        "test": [examples[index] for index in sorted(test_indices)],
    }


def format_record(example: dict[str, Any], split: str) -> dict[str, Any]:
    """Attach the exact ChatML training text and message list to an example."""
    messages = training_messages(example["context"], example["question"], example["answer"])
    return {
        "id": f"{split}_{example['source_index']:06d}",
        "source_index": example["source_index"],
        "split": split,
        "question": example["question"],
        "context": example["context"],
        "answer": example["answer"],
        "messages": messages,
        "text": messages_to_chatml(messages),
    }


def fingerprint_test_set(records: Sequence[dict[str, Any]]) -> str:
    """Stable fingerprint of the held-out test set (indices + questions + SQL)."""
    payload = "\n".join(
        f"{record['source_index']}\t{record['question']}\t{record['answer']}"
        for record in sorted(records, key=lambda item: int(item["source_index"]))
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _resolve_output_dir(config: dict[str, Any], override: str | None) -> Path:
    value = override or config.get("output_dir") or "data/processed"
    path = Path(value)
    if not path.is_absolute():
        path = ROOT / path
    return path


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Prepare chat-formatted SQL Create Context splits."
    )
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="YAML config path")
    parser.add_argument("--output-dir", default=None, help="Override data.output_dir")
    parser.add_argument("--train-size", type=int, default=None, help="Training pool size")
    parser.add_argument("--val-ratio", type=float, default=None, help="Validation fraction of pool")
    parser.add_argument("--test-size", type=int, default=None, help="Held-out test size")
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    parser.add_argument("--local-file", default=None, help="Offline JSON/JSONL dataset")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Regenerate the fixed test set (default: re-use data/processed/test.jsonl)",
    )
    args = parser.parse_args(argv)

    config = load_config(args.config)
    data_config = config.get("data") or {}

    train_size = args.train_size or int(data_config.get("train_pool_size", 4000))
    val_ratio = args.val_ratio if args.val_ratio is not None else float(data_config.get("val_ratio", 0.05))
    test_size = args.test_size or int(data_config.get("test_size", 300))
    seed = args.seed if args.seed is not None else int(config.get("seed", 42))
    local_file = args.local_file or data_config.get("local_file")
    dataset_name = str(data_config.get("dataset_name", DATASET_NAME))

    output_dir = _resolve_output_dir(data_config, args.output_dir)
    test_path = output_dir / "test.jsonl"

    fixed_test_indices: list[int] | None = None
    existing_test: list[dict[str, Any]] | None = None
    if test_path.exists() and not args.overwrite:
        existing_test = read_jsonl(test_path)
        fixed_test_indices = [int(record["source_index"]) for record in existing_test]
        print(
            f"[data] Re-using fixed test set: {test_path} "
            f"({len(fixed_test_indices)} examples)"
        )

    print(f"[data] Loading {('local file ' + str(local_file)) if local_file else dataset_name} ...")
    examples = load_examples(dataset_name=dataset_name, local_file=local_file)
    print(f"[data] {len(examples):,} usable examples")

    splits = make_splits(
        examples,
        train_size=train_size,
        val_ratio=val_ratio,
        test_size=test_size,
        seed=seed,
        fixed_test_indices=fixed_test_indices,
    )

    train_records = [format_record(item, "train") for item in splits["train"]]
    val_records = [format_record(item, "validation") for item in splits["validation"]]

    if existing_test is not None:
        test_records = existing_test
    else:
        test_records = [format_record(item, "test") for item in splits["test"]]

    output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(output_dir / "train.jsonl", train_records)
    write_jsonl(output_dir / "validation.jsonl", val_records)
    if existing_test is None:
        write_jsonl(test_path, test_records)

    fingerprint = fingerprint_test_set(test_records)
    info = {
        "dataset": f"local:{local_file}" if local_file else dataset_name,
        "seed": seed,
        "dataset_size": len(examples),
        "train_pool_size": train_size,
        "val_ratio": val_ratio,
        "train_size": len(train_records),
        "validation_size": len(val_records),
        "test_size": len(test_records),
        "test_fingerprint": fingerprint,
        "system_prompt_sha256": _sha256_text(SYSTEM_PROMPT),
        "created_utc": datetime.now(UTC).isoformat(),
        "files": {
            "train": "train.jsonl",
            "validation": "validation.jsonl",
            "test": "test.jsonl",
        },
    }
    with (output_dir / "dataset_info.json").open("w", encoding="utf-8") as handle:
        json.dump(info, handle, indent=2, ensure_ascii=False)
        handle.write("\n")

    print(
        f"[data] Wrote {len(train_records):,} train / "
        f"{len(val_records):,} validation / {len(test_records):,} test examples to {output_dir}"
    )
    print(f"[data] Test fingerprint: {fingerprint}")
    print("[data] Next: inspect data/processed/dataset_info.json, then continue with training.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
