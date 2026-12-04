"""Tests for the semantic pipeline integrated into the application service."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from app_core.guardrails import ExecutionResult, check_sql
from app_core.semantic import load_metadata
from app_core.service import ask

ROOT = Path(__file__).resolve().parents[1]
METADATA_PATH = ROOT / "metadata" / "demo_inventory.json"
SCHEMA = """CREATE TABLE inv_detail (
    id INTEGER PRIMARY KEY,
    item_name TEXT NOT NULL,
    quantity INTEGER NOT NULL,
    unit_price REAL NOT NULL,
    supplier_id INTEGER REFERENCES suppliers(id),
    received_on DATE
);
CREATE TABLE suppliers (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    city TEXT
);"""


def _metadata():
    return load_metadata(METADATA_PATH)


def _execution(sql: str, schema: str, **kwargs: Any) -> ExecutionResult:
    return ExecutionResult(
        columns=["name"],
        rows=[["Acme Supply"]],
        row_count=1,
        truncated=False,
        timeout_seconds=kwargs.get("timeout_seconds", 2.0),
        row_cap=kwargs.get("row_cap", 100),
        sql=sql,
    )


def test_ask_blocks_unresolved_clarification_before_generation() -> None:
    calls: list[int] = []

    def generate(
        schema: str,
        question: str,
        mode: str,
        feedback: str | None = None,
        extra_context: str | None = None,
    ) -> str:
        del schema, question, mode, feedback, extra_context
        calls.append(1)
        return "SELECT name FROM suppliers"

    result = ask(
        "Which is the best supplier?",
        SCHEMA,
        metadata=_metadata(),
        generate_fn=generate,
        auto_retry=False,
    )

    assert result.ok is False
    assert result.clarification is not None
    assert result.clarification.needs_clarification is True
    assert result.clarification.first_unresolved is not None
    assert result.error is not None and "Clarification required" in result.error
    assert result.linked_schema is None
    assert calls == []


def test_ask_resolves_clarification_and_adds_context() -> None:
    seen: dict[str, str | None] = {}

    def generate(
        schema: str,
        question: str,
        mode: str,
        feedback: str | None = None,
        extra_context: str | None = None,
    ) -> str:
        del question, mode, feedback
        seen["schema"] = schema
        seen["extra_context"] = extra_context
        return "SELECT name FROM suppliers"

    result = ask(
        "Which is the best supplier?",
        SCHEMA,
        metadata=_metadata(),
        clarification_selection="Highest total inventory value",
        generate_fn=generate,
        execute_fn=_execution,
        auto_retry=False,
    )

    assert result.ok is True
    assert result.clarification is not None
    assert result.clarification.needs_clarification is False
    assert result.clarification_resolution is not None
    assert seen["extra_context"] is not None
    assert "Clarification:" in seen["extra_context"]
    assert "Selected interpretation: Highest total inventory value" in seen["extra_context"]
    assert "supplier_inventory_value" in seen["extra_context"]
    assert "inv_detail" in (seen["schema"] or "")
    assert "suppliers" in (seen["schema"] or "")
    assert result.linked_schema is not None
    assert {"inv_detail", "suppliers"}.issubset(set(result.linked_schema.tables))
    assert any("supplier_inventory_value" in warning for warning in result.semantic_warnings)


def test_ask_uses_linked_schema_for_prompt_and_full_schema_for_safety() -> None:
    seen: dict[str, str] = {}

    def generate(
        schema: str,
        question: str,
        mode: str,
        feedback: str | None = None,
        extra_context: str | None = None,
    ) -> str:
        del question, mode, feedback, extra_context
        seen["prompt_schema"] = schema
        return "SELECT item_name FROM inv_detail"

    def validate(sql: str, schema: str):
        seen["check_schema"] = schema
        return check_sql(sql, schema)

    def execute(sql: str, schema: str, **kwargs: Any) -> ExecutionResult:
        seen["execute_schema"] = schema
        return _execution(sql, schema, **kwargs)

    result = ask(
        "Show all the PC data.",
        SCHEMA,
        metadata=_metadata(),
        generate_fn=generate,
        check_fn=validate,
        execute_fn=execute,
        auto_retry=False,
    )

    assert result.ok is True
    assert result.linked_schema is not None
    assert result.linked_schema.tables == ("inv_detail",)
    assert "inv_detail" in seen["prompt_schema"]
    assert seen["prompt_schema"].count("CREATE TABLE") == 1
    assert seen["check_schema"] == SCHEMA
    assert seen["execute_schema"] == SCHEMA
    assert "Dialect: SQLite." in result.semantic_context


def test_ask_adds_non_blocking_semantic_warning() -> None:
    def generate(
        schema: str,
        question: str,
        mode: str,
        feedback: str | None = None,
        extra_context: str | None = None,
    ) -> str:
        del schema, question, mode, feedback, extra_context
        return "SELECT item_name FROM inv_detail"

    result = ask(
        "What is the total inventory value for each item?",
        SCHEMA,
        metadata=_metadata(),
        generate_fn=generate,
        execute_fn=_execution,
        auto_retry=False,
    )

    assert result.ok is True
    assert result.verdict is not None and result.verdict.ok is True
    assert result.semantic_warnings
    assert any("inventory_value" in warning for warning in result.semantic_warnings)
    assert any("quantity" in warning for warning in result.semantic_warnings)


def test_ask_auto_retry_forwards_semantic_context() -> None:
    contexts: list[str | None] = []

    def generate(
        schema: str,
        question: str,
        mode: str,
        feedback: str | None = None,
        extra_context: str | None = None,
    ) -> str:
        del schema, question, mode, feedback
        contexts.append(extra_context)
        return "SELECT item_name FROM inv_detail"

    result = ask(
        "Show all the PC data.",
        SCHEMA,
        metadata=_metadata(),
        generate_fn=generate,
        execute_fn=_execution,
        auto_retry=True,
        max_retries=0,
    )

    assert result.ok is True
    assert contexts
    assert contexts[0] is not None and "Dialect: SQLite." in contexts[0]


def test_ask_keeps_already_resolved_clarification_context() -> None:
    seen: list[str | None] = []

    def generate(
        schema: str,
        question: str,
        mode: str,
        feedback: str | None = None,
        extra_context: str | None = None,
    ) -> str:
        del schema, question, mode, feedback
        seen.append(extra_context)
        return "SELECT name FROM suppliers"

    result = ask(
        "Which supplier has the highest total inventory value?",
        SCHEMA,
        metadata=_metadata(),
        generate_fn=generate,
        execute_fn=_execution,
        auto_retry=False,
    )

    assert result.ok is True
    assert result.clarification is not None
    assert result.clarification.needs_clarification is False
    assert seen and seen[0] is not None
    assert "Selected interpretation" in seen[0]


def test_ask_reports_unknown_clarification_selection() -> None:
    result = ask(
        "Which is the best supplier?",
        SCHEMA,
        metadata=_metadata(),
        clarification_selection="Not an offered option",
        generate_fn=lambda *args, **kwargs: "SELECT name FROM suppliers",
        auto_retry=False,
    )

    assert result.ok is False
    assert result.clarification is not None
    assert result.error is not None
    assert "unknown clarification selection" in result.error


def test_ask_result_to_dict_includes_semantic_trace() -> None:
    def generate(
        schema: str,
        question: str,
        mode: str,
        feedback: str | None = None,
        extra_context: str | None = None,
    ) -> str:
        del schema, question, mode, feedback, extra_context
        return "SELECT item_name FROM inv_detail"

    result = ask(
        "Show all the PC data.",
        SCHEMA,
        metadata=_metadata(),
        generate_fn=generate,
        execute_fn=_execution,
        auto_retry=False,
    )

    payload = result.to_dict()
    assert payload["linked_schema"]["tables"] == ["inv_detail"]
    assert "Dialect: SQLite." in payload["semantic_context"]
    assert isinstance(payload["semantic_warnings"], list)
