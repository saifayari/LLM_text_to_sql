"""Tests for the deterministic data split / chat formatting pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from data.prepare_data import (
    format_record,
    make_splits,
    read_jsonl,
    fingerprint_test_set,
    write_jsonl,
)
from app_core.prompts import SYSTEM_PROMPT


def _examples(count: int) -> list[dict]:
    return [
        {
            "source_index": index,
            "question": f"Question {index}?",
            "context": "CREATE TABLE t (id INTEGER PRIMARY KEY, name TEXT);",
            "answer": f"SELECT name FROM t WHERE id = {index};",
        }
        for index in range(count)
    ]


def test_make_splits_sizes_and_disjointness() -> None:
    splits = make_splits(_examples(5000), train_size=4000, val_ratio=0.05, test_size=300, seed=42)
    assert len(splits["train"]) == 3800
    assert len(splits["validation"]) == 200
    assert len(splits["test"]) == 300

    train_indices = {item["source_index"] for item in splits["train"]}
    val_indices = {item["source_index"] for item in splits["validation"]}
    test_indices = {item["source_index"] for item in splits["test"]}
    assert not train_indices & val_indices
    assert not train_indices & test_indices
    assert not val_indices & test_indices
    assert len(train_indices | val_indices | test_indices) == 4300


def test_make_splits_is_deterministic() -> None:
    first = make_splits(_examples(1000), train_size=500, val_ratio=0.05, test_size=100, seed=42)
    second = make_splits(_examples(1000), train_size=500, val_ratio=0.05, test_size=100, seed=42)
    assert first == second


def test_fixed_test_set_is_reused_and_excluded_from_training() -> None:
    examples = _examples(1000)
    initial = make_splits(examples, train_size=500, val_ratio=0.05, test_size=100, seed=42)
    fixed_indices = [item["source_index"] for item in initial["test"]]

    rerun = make_splits(
        examples,
        train_size=500,
        val_ratio=0.05,
        test_size=100,
        seed=42,
        fixed_test_indices=fixed_indices,
    )
    assert [item["source_index"] for item in rerun["test"]] == sorted(fixed_indices)
    assert not {item["source_index"] for item in rerun["train"]} & set(fixed_indices)
    assert not {item["source_index"] for item in rerun["validation"]} & set(fixed_indices)


def test_unknown_fixed_test_index_raises() -> None:
    with pytest.raises(ValueError, match="not present"):
        make_splits(_examples(100), train_size=50, test_size=10, seed=42, fixed_test_indices=[999])


def test_format_record_uses_shared_system_prompt() -> None:
    example = _examples(1)[0]
    record = format_record(example, "train")
    assert record["messages"][0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert record["messages"][-1]["role"] == "assistant"
    assert record["messages"][-1]["content"] == example["answer"]
    assert record["text"].startswith("<|im_start|>system\n")
    assert "<|im_start|>assistant\nSELECT name" in record["text"]
    assert record["text"].endswith("<|im_end|>\n")


def test_jsonl_round_trip(tmp_path: Path) -> None:
    records = [_examples(2)[0], _examples(2)[1]]
    path = tmp_path / "nested" / "records.jsonl"
    assert write_jsonl(path, records) == 2
    assert read_jsonl(path) == records


def test_test_fingerprint_is_stable_and_sensitive() -> None:
    records = [format_record(item, "test") for item in _examples(3)]
    assert fingerprint_test_set(records) == fingerprint_test_set(list(reversed(records)))
    changed = [dict(record) for record in records]
    changed[0]["question"] = "A different question?"
    assert fingerprint_test_set(records) != fingerprint_test_set(changed)
