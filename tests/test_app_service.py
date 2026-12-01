"""Tests for the Streamlit application workflow (no Streamlit, no model)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from app_core.demo import DEMO_CASES, get_demo_case, inspect_schema
from app_core.guardrails import (
    ExecutionResult,
    SQLiteExecutionError,
    UNANSWERABLE,
)
from app_core.service import (
    ask,
    default_gguf_path,
    fix_sql,
    resolve_local_model_path,
)

CASE = DEMO_CASES[0]
SCHEMA = CASE.schema
VALID_SQL = "SELECT name FROM employees"


def _execution(sql: str, schema: str, **kwargs: Any) -> ExecutionResult:
    return ExecutionResult(
        columns=["name"],
        rows=[["Alice"]],
        row_count=1,
        truncated=False,
        timeout_seconds=kwargs.get("timeout_seconds", 2.0),
        row_cap=kwargs.get("row_cap", 100),
        sql=sql,
    )


def _generate(sql: str):
    def generate(
        schema: str,
        question: str,
        mode: str,
        feedback: str | None = None,
    ) -> str:
        del schema, question, mode, feedback
        return sql

    return generate


def test_ask_success_returns_sql_rows_and_verdict() -> None:
    result = ask(
        "List employee names",
        SCHEMA,
        generate_fn=_generate(VALID_SQL),
        execute_fn=_execution,
        auto_retry=False,
    )

    assert result.ok is True
    assert result.sql == VALID_SQL
    assert result.verdict is not None and result.verdict.ok is True
    assert result.execution is not None
    assert result.execution.rows == [["Alice"]]
    assert result.attempts == 1
    assert result.error is None
    assert result.latency_ms >= 0


def test_ask_rejects_hallucinated_identifier_without_executing() -> None:
    executed: list[str] = []

    def execute(sql: str, schema: str, **kwargs: Any) -> ExecutionResult:
        executed.append(sql)
        return _execution(sql, schema, **kwargs)

    result = ask(
        "List employee names",
        SCHEMA,
        generate_fn=_generate("SELECT missing_column FROM employees"),
        execute_fn=execute,
        auto_retry=False,
    )

    assert result.ok is False
    assert result.verdict is not None and result.verdict.ok is False
    assert "missing_column" in result.verdict.hallucinated_identifiers
    assert result.error is not None and "Guardrail rejected" in result.error
    assert executed == []


def test_ask_surfaces_execution_error() -> None:
    def failing_execute(sql: str, schema: str, **kwargs: Any) -> ExecutionResult:
        raise SQLiteExecutionError("SQLite execution error: boom")

    result = ask(
        "List employee names",
        SCHEMA,
        generate_fn=_generate(VALID_SQL),
        execute_fn=failing_execute,
        auto_retry=False,
    )

    assert result.ok is False
    assert result.verdict is not None and result.verdict.ok is True
    assert result.error is not None and "boom" in result.error
    assert result.execution is None


def test_ask_unanswerable_is_not_executed() -> None:
    result = ask(
        "Who won the 1994 world cup?",
        SCHEMA,
        generate_fn=_generate(UNANSWERABLE),
        execute_fn=_execution,
        auto_retry=False,
    )

    assert result.ok is False
    assert result.verdict is not None
    assert result.verdict.reason == UNANSWERABLE
    assert result.execution is None
    assert result.error is None


def test_ask_auto_retry_recovers_from_guardrail_rejection() -> None:
    calls: list[int] = []

    def generate(
        schema: str,
        question: str,
        mode: str,
        feedback: str | None = None,
    ) -> str:
        del schema, question, mode, feedback
        calls.append(1)
        if len(calls) == 1:
            return "SELECT missing_column FROM employees"
        return VALID_SQL

    result = ask(
        "List employee names",
        SCHEMA,
        generate_fn=generate,
        execute_fn=_execution,
        auto_retry=True,
        max_retries=1,
    )

    assert result.ok is True
    assert result.attempts == 2
    assert len(result.history) == 2
    assert result.history[0].ok is False
    assert result.history[1].ok is True


def test_ask_auto_retry_exhaustion_is_reported() -> None:
    result = ask(
        "List employee names",
        SCHEMA,
        generate_fn=_generate("SELECT missing_column FROM employees"),
        execute_fn=_execution,
        auto_retry=True,
        max_retries=1,
    )

    assert result.ok is False
    assert result.attempts == 2
    assert result.error is not None and "failed after 2 attempts" in result.error


def test_ask_passes_hint_sql_only_to_the_executor() -> None:
    seen: list[str | None] = []

    def execute(sql: str, schema: str, **kwargs: Any) -> ExecutionResult:
        seen.append(kwargs.get("hint_sql"))
        return _execution(sql, schema, **kwargs)

    hint = "SELECT name FROM employees WHERE dept_id = 1"
    result = ask(
        "List employee names",
        SCHEMA,
        generate_fn=_generate(VALID_SQL),
        execute_fn=execute,
        auto_retry=False,
        hint_sql=hint,
    )

    assert result.ok is True
    assert seen == [hint]


def test_ask_requires_model_or_generator() -> None:
    result = ask("List employee names", SCHEMA)
    assert result.ok is False
    assert result.error is not None and "not loaded" in result.error


def test_ask_rejects_empty_question_and_schema() -> None:
    no_question = ask("", SCHEMA, generate_fn=_generate(VALID_SQL))
    assert no_question.ok is False
    assert no_question.error == "Please provide a question."

    no_schema = ask("q", "", generate_fn=_generate(VALID_SQL))
    assert no_schema.ok is False
    assert no_schema.error == "Please provide a schema."


def test_ask_reports_generation_failure() -> None:
    def failing_generate(
        schema: str,
        question: str,
        mode: str,
        feedback: str | None = None,
    ) -> str:
        del schema, question, mode, feedback
        raise RuntimeError("model exploded")

    result = ask(
        "List employee names",
        SCHEMA,
        generate_fn=failing_generate,
        auto_retry=False,
    )
    assert result.ok is False
    assert result.error is not None and "Generation failed" in result.error


def test_fix_sql_uses_repair_feedback_and_validates() -> None:
    seen_feedback: list[str | None] = []

    def generate(
        schema: str,
        question: str,
        mode: str,
        feedback: str | None = None,
    ) -> str:
        del schema, question, mode
        seen_feedback.append(feedback)
        return VALID_SQL

    result = fix_sql(
        SCHEMA,
        "SELECT name FROM employees WHERE dept_name = 'Sales';",
        "no such column: dept_name",
        generate_fn=generate,
        execute_fn=_execution,
    )

    assert result.ok is True
    assert result.sql == VALID_SQL
    assert seen_feedback and seen_feedback[0] is not None
    assert "no such column: dept_name" in seen_feedback[0]


def test_inspect_schema_returns_tables_columns_and_samples() -> None:
    info = inspect_schema(SCHEMA, hint_sql=CASE.examples[0].hint_sql)

    assert info.table_count == 2
    assert info.column_count == 7
    employees = info.table("employees")
    assert employees.row_count == 6
    assert "name" in [column.name for column in employees.columns]
    assert len(employees.sample_rows) <= 5
    assert len(employees.sample_columns) == len(employees.columns)


def test_demo_catalog_is_consistent() -> None:
    assert len(DEMO_CASES) == 3
    assert {case.key for case in DEMO_CASES} == {"employees", "ecommerce", "school"}

    for case in DEMO_CASES:
        assert case.example_questions
        assert case.hint_for(case.example_questions[0]) is not None
        info = inspect_schema(case.schema, hint_sql=case.examples[0].hint_sql)
        assert info.table_count >= 2
        assert info.row_count > 0


def test_get_demo_case_unknown_key_raises() -> None:
    try:
        get_demo_case("nope")
    except KeyError:
        return
    raise AssertionError("KeyError expected")


def test_model_path_resolution_prefers_env_then_local_default() -> None:
    root = Path("C:/repo")
    assert resolve_local_model_path(root) == default_gguf_path(root)
    assert default_gguf_path(root).name == "qwen2.5-coder-1.5b-sql-q4_k_m.gguf"

    env_path = "C:/models/custom.gguf"
    assert resolve_local_model_path(root, env_path=env_path) == Path(env_path)
