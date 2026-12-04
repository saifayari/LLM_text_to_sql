"""Tests for the retry-on-SQL-error agent loop."""

from __future__ import annotations

from typing import Any

from app_core.agent import run_with_retry
from app_core.guardrails import UNANSWERABLE, ExecutionResult, UnsafeSQLError, check_sql
from app_core.inference import InferenceError

SCHEMA = """
CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT, email TEXT, age INTEGER);
CREATE TABLE orders (id INTEGER PRIMARY KEY, user_id INTEGER, amount REAL);
"""


def _execution(sql: str, schema: str, **kwargs: Any) -> ExecutionResult:
    return ExecutionResult(
        columns=["x"],
        rows=[[1]],
        row_count=1,
        truncated=False,
        timeout_seconds=kwargs.get("timeout_seconds", 2.0),
        row_cap=kwargs.get("row_cap", 100),
        sql=sql,
    )


def test_retry_on_guardrail_failure() -> None:
    calls: list[str | None] = []

    def fake_generate(schema: str, question: str, mode: str, feedback: str | None = None) -> str:
        calls.append(feedback)
        if len(calls) == 1:
            return "DROP TABLE users;"
        return "SELECT name FROM users;"

    result = run_with_retry(
        SCHEMA,
        "List names",
        "zero_shot",
        generate_fn=fake_generate,
        execute_fn=_execution,
        max_retries=2,
    )
    assert result.ok is True
    assert result.sql == "SELECT name FROM users;"
    assert result.attempts == 2
    assert len(result.history) == 2
    assert result.history[0].ok is False
    assert result.history[0].reason
    assert result.history[1].ok is True
    assert calls[0] is None
    assert calls[1] is not None and "DROP TABLE users" in calls[1]
    assert "safe SQLite SELECT query" in calls[1]


def test_retry_on_hallucinated_identifier_feeds_back() -> None:
    seen: list[str | None] = []

    def fake_generate(schema: str, question: str, mode: str, feedback: str | None = None) -> str:
        seen.append(feedback)
        return "SELECT secret FROM users;" if len(seen) == 1 else "SELECT name FROM users;"

    result = run_with_retry(
        SCHEMA, "q", "zero_shot", generate_fn=fake_generate, execute_fn=_execution
    )
    assert result.ok is True
    assert seen[1] is not None and "secret" in seen[1]


def test_retry_on_execution_error() -> None:
    attempts = {"n": 0}

    def fake_generate(schema: str, question: str, mode: str, feedback: str | None = None) -> str:
        attempts["n"] += 1
        return "SELECT name FROM users;"

    def flaky_execute(sql: str, schema: str, **kwargs: Any) -> ExecutionResult:
        if attempts["n"] == 1:
            raise UnsafeSQLError(
                type(
                    "V",
                    (),
                    {"reason": "no such column", "hallucinated_identifiers": [], "sql": sql},
                )()
            )
        return _execution(sql, schema, **kwargs)

    result = run_with_retry(
        SCHEMA, "q", "zero_shot", generate_fn=fake_generate, execute_fn=flaky_execute
    )
    assert result.ok is True
    assert result.attempts == 2


def test_max_retries_is_two_additional_attempts() -> None:
    def always_bad(schema: str, question: str, mode: str, feedback: str | None = None) -> str:
        return "DROP TABLE users;"

    result = run_with_retry(
        SCHEMA, "q", "zero_shot", generate_fn=always_bad, execute_fn=_execution, max_retries=2
    )
    assert result.ok is False
    assert result.attempts == 3
    assert len(result.history) == 3


def test_zero_retries_means_single_attempt() -> None:
    def always_bad(schema: str, question: str, mode: str, feedback: str | None = None) -> str:
        return "DROP TABLE users;"

    result = run_with_retry(
        SCHEMA, "q", "zero_shot", generate_fn=always_bad, execute_fn=_execution, max_retries=0
    )
    assert result.attempts == 1


def test_unanswerable_not_retried() -> None:
    def fake_generate(schema: str, question: str, mode: str, feedback: str | None = None) -> str:
        return UNANSWERABLE

    result = run_with_retry(SCHEMA, "q", "zero_shot", generate_fn=fake_generate, max_retries=2)
    assert result.ok is False
    assert result.reason == UNANSWERABLE
    assert result.attempts == 1


def test_generation_error_retried() -> None:
    calls = {"n": 0}

    def fake_generate(schema: str, question: str, mode: str, feedback: str | None = None) -> str:
        calls["n"] += 1
        if calls["n"] == 1:
            raise InferenceError("boom")
        return "SELECT name FROM users;"

    result = run_with_retry(
        SCHEMA, "q", "zero_shot", generate_fn=fake_generate, execute_fn=_execution
    )
    assert result.ok is True
    assert result.attempts == 2


def test_agent_runs_on_real_sandbox_without_fake_executor() -> None:
    def fake_generate(schema: str, question: str, mode: str, feedback: str | None = None) -> str:
        return "SELECT name FROM users;"

    result = run_with_retry(SCHEMA, "List names", "zero_shot", generate_fn=fake_generate)
    assert result.ok is True
    assert result.result is not None
    assert "name" in result.result.columns


def test_prompt_schema_and_context_do_not_replace_validation_schema() -> None:
    seen: dict[str, str | None] = {}
    prompt_schema = "CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT);"

    def fake_generate(
        schema: str,
        question: str,
        mode: str,
        feedback: str | None = None,
        extra_context: str | None = None,
    ) -> str:
        del question, mode, feedback
        seen["prompt_schema"] = schema
        seen["extra_context"] = extra_context
        return "SELECT name FROM users;"

    def fake_check(sql: str, schema: str):
        seen["check_schema"] = schema
        return check_sql(sql, schema)

    result = run_with_retry(
        SCHEMA,
        "q",
        "zero_shot",
        generate_fn=fake_generate,
        check_fn=fake_check,
        execute_fn=_execution,
        prompt_schema=prompt_schema,
        extra_context="Semantic context",
        max_retries=0,
    )

    assert result.ok is True
    assert seen["prompt_schema"] == prompt_schema
    assert seen["extra_context"] == "Semantic context"
    assert seen["check_schema"] == SCHEMA


def test_negative_max_retries_rejected() -> None:
    def fake_generate(schema: str, question: str, mode: str, feedback: str | None = None) -> str:
        return "SELECT 1;"

    try:
        run_with_retry(SCHEMA, "q", "zero_shot", generate_fn=fake_generate, max_retries=-1)
    except ValueError:
        return
    raise AssertionError("ValueError expected")
