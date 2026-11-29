"""Tests for evaluation helpers and per-example scoring."""

from __future__ import annotations

from app_core.inference import GenerationConfig
from eval.evaluate import (
    evaluate_example,
    exact_match,
    has_order_by,
    normalize_sql,
    result_set_equal,
)

SCHEMA = "CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT);"
GOLD = "SELECT name FROM users;"


class FakeModel:
    def __init__(self, content: str) -> None:
        self.content = content

    def create_chat_completion(self, **kwargs):  # type: ignore[no-untyped-def]
        return {"choices": [{"message": {"content": self.content}}]}


def test_result_set_equal_order_insensitive_by_default() -> None:
    assert result_set_equal([[1, "a"], [2, "b"]], [[2, "b"], [1, "a"]], ordered=False)
    assert not result_set_equal([[1, "a"], [2, "b"]], [[2, "b"], [1, "a"]], ordered=True)


def test_result_set_equal_numeric_equivalence_and_null() -> None:
    assert result_set_equal([[1]], [[1.0]], ordered=True)
    assert result_set_equal([[None]], [[None]], ordered=True)
    assert not result_set_equal([[1]], [[None]], ordered=True)


def test_has_order_by() -> None:
    assert has_order_by("SELECT name FROM users ORDER BY name;")
    assert not has_order_by("SELECT name FROM users;")


def test_normalize_sql_and_exact_match() -> None:
    assert normalize_sql("SELECT   NAME FROM users;") == "select name from users"
    assert exact_match("SELECT name FROM users", "SELECT   name\nFROM users;")
    assert not exact_match("SELECT email FROM users", GOLD)


def test_evaluate_example_correct() -> None:
    metrics = evaluate_example(
        record={"id": "1", "question": "List names", "context": SCHEMA, "answer": GOLD},
        model=FakeModel("```sql\nSELECT name FROM users;\n```"),
        mode="zero_shot",
        generation=GenerationConfig(max_tokens=64, temperature=0.0),
        agent=False,
        max_retries=2,
        timeout_seconds=2.0,
        row_cap=100,
        rows_per_table=6,
        seed=42,
    )
    assert metrics.execution_accuracy is True
    assert metrics.exact_match is True
    assert metrics.valid_sql is True
    assert metrics.safe_sql is True
    assert metrics.gold_executable is True
    assert metrics.hallucinated_identifiers == []


def test_evaluate_example_hallucination_not_correct() -> None:
    metrics = evaluate_example(
        record={"id": "1", "question": "q", "context": SCHEMA, "answer": GOLD},
        model=FakeModel("SELECT secret FROM users;"),
        mode="zero_shot",
        generation=GenerationConfig(),
        agent=False,
        max_retries=2,
        timeout_seconds=2.0,
        row_cap=100,
        rows_per_table=6,
        seed=42,
    )
    assert metrics.execution_accuracy is False
    assert metrics.valid_sql is False
    assert "secret" in metrics.hallucinated_identifiers


def test_evaluate_example_unanswerable() -> None:
    metrics = evaluate_example(
        record={"id": "1", "question": "q", "context": SCHEMA, "answer": GOLD},
        model=FakeModel("UNANSWERABLE"),
        mode="zero_shot",
        generation=GenerationConfig(),
        agent=False,
        max_retries=2,
        timeout_seconds=2.0,
        row_cap=100,
        rows_per_table=6,
        seed=42,
    )
    assert metrics.unanswerable is True
    assert metrics.execution_accuracy is False
    assert metrics.valid_sql is False
