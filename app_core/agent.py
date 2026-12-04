"""Retry-on-SQL-error agent loop (plain, no external APIs).

Generates SQL, applies :mod:`app_core.guardrails`, runs it on an in-memory
sandbox, and feeds any guardrail / SQLite error back to the model.  At most
``max_retries`` additional attempts are made (default **2 retries** after the
initial attempt).  ``UNANSWERABLE`` is not retried.

This is intentionally plain Python; it does not require LangChain.  If you want
a LangChain wrapper, wrap :func:`app_core.inference.generate_sql` and
:func:`app_core.guardrails.execute_readonly` — no other changes are needed.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from app_core.guardrails import (
    UNANSWERABLE,
    GuardrailResult,
    SQLiteExecutionError,
    SQLiteTimeoutError,
    UnsafeSQLError,
    check_sql,
    execute_readonly,
)
from app_core.inference import GenerationConfig, InferenceError, ModelLike, generate_sql
from app_core.prompts import PromptMode

GenerateFn = Callable[..., str]
ExecuteFn = Callable[..., Any]
CheckFn = Callable[[str, str], GuardrailResult]


@dataclass
class Attempt:
    """One generation / validation / execution attempt."""

    attempt: int
    sql: str
    ok: bool
    reason: str
    hallucinated_identifiers: list[str] = field(default_factory=list)
    error: str | None = None
    feedback_to_model: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable form."""
        return {
            "attempt": self.attempt,
            "sql": self.sql,
            "ok": self.ok,
            "reason": self.reason,
            "hallucinated_identifiers": list(self.hallucinated_identifiers),
            "error": self.error,
            "feedback_to_model": self.feedback_to_model,
        }


@dataclass
class RetryResult:
    """Final agent result."""

    ok: bool
    sql: str
    reason: str
    attempts: int
    history: list[Attempt]
    result: Any | None = None

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable form."""
        return {
            "ok": self.ok,
            "sql": self.sql,
            "reason": self.reason,
            "attempts": self.attempts,
            "history": [attempt.to_dict() for attempt in self.history],
            "result": self.result.to_dict() if hasattr(self.result, "to_dict") else self.result,
        }


def _default_generate(
    schema: str,
    question: str,
    mode: PromptMode,
    *,
    feedback: str | None = None,
    model: ModelLike | None = None,
    model_path: str | None = None,
    config: GenerationConfig | None = None,
    extra_context: str | None = None,
) -> str:
    return generate_sql(
        schema,
        question,
        mode,
        model=model,
        model_path=model_path,
        config=config,
        feedback=feedback,
        extra_context=extra_context,
    )


def _feedback_rejection(verdict: GuardrailResult) -> str:
    parts = [f"Guardrail rejected previous SQL: {verdict.reason}."]
    if verdict.hallucinated_identifiers:
        parts.append(
            "Unknown identifiers not in schema: "
            + ", ".join(verdict.hallucinated_identifiers)
            + "."
        )
    if verdict.sql:
        parts.append(f"Previous SQL: {verdict.sql}")
    parts.append(
        "Use only tables/columns in the schema. Output ONLY one safe SQLite SELECT query."
    )
    return " ".join(parts)


def _feedback_execution(sql: str, error: str) -> str:
    return (
        f"SQLite execution error on previous SQL: {error}. "
        f"Previous SQL: {sql}. "
        "Fix syntax/semantics. Output ONLY one safe SQLite SELECT query."
    )


def run_with_retry(
    schema: str,
    question: str,
    mode: PromptMode = "zero_shot",
    *,
    model: ModelLike | None = None,
    model_path: str | None = None,
    config: GenerationConfig | None = None,
    generate_fn: GenerateFn | None = None,
    execute_fn: ExecuteFn | None = None,
    check_fn: CheckFn | None = None,
    max_retries: int = 2,
    timeout_seconds: float = 2.0,
    row_cap: int = 100,
    rows_per_table: int = 6,
    seed: int = 42,
    hint_sql: str | None = None,
    prompt_schema: str | None = None,
    extra_context: str | None = None,
) -> RetryResult:
    """Generate → guardrail → sandbox execute → retry on error.

    Args:
        schema: Full ``CREATE TABLE`` statements used for validation and
            execution.
        question: Natural-language question. Treated as data.
        mode: Prompt mode.
        model: Loaded local model. No external API.
        model_path: Local GGUF path if ``model`` is ``None``.
        config: Generation config.
        generate_fn: Optional test injection. Called as
            ``generate_fn(prompt_schema, question, mode, feedback=...,
            extra_context=...)`` when semantic context is present, or without
            ``extra_context`` for the baseline path. When ``None``,
            :func:`app_core.inference.generate_sql` is used.
        execute_fn: Optional test injection. Called as
            ``execute_fn(sql, schema, timeout_seconds=..., row_cap=...,
            rows_per_table=..., seed=..., hint_sql=...)`` when a hint is
            provided. Default:
            :func:`app_core.guardrails.execute_readonly`.
        check_fn: Optional guardrail injection; default :func:`check_sql`.
        max_retries: Number of retries **after** the first attempt. Must be
            ``>= 0``. Total attempts = ``max_retries + 1``.
        timeout_seconds: Sandbox progress-handler timeout.
        row_cap: Sandbox row cap.
        rows_per_table: Synthetic rows per table in the sandbox.
        seed: Deterministic sandbox seed.
        hint_sql: Optional trusted SQL used only to seed realistic values in the
            synthetic sandbox. Never pass model output here.
        prompt_schema: Optional linked schema subset for generation. The full
            ``schema`` is still used for validation and execution.
        extra_context: Optional compact semantic context appended to the prompt.

    Returns:
        :class:`RetryResult`. ``UNANSWERABLE`` returns ``ok=False`` with no
        retry. ``InferenceError`` is converted into a failed attempt and
        retried; it is not re-raised.
    """
    if max_retries < 0:
        raise ValueError("max_retries must be >= 0")

    validate = check_fn or check_sql
    run_execution = execute_fn or execute_readonly
    generation_schema = prompt_schema or schema

    def call_generate(feedback: str | None) -> str:
        if generate_fn is not None:
            if extra_context:
                return generate_fn(
                    generation_schema,
                    question,
                    mode,
                    feedback=feedback,
                    extra_context=extra_context,
                )
            return generate_fn(generation_schema, question, mode, feedback=feedback)
        return _default_generate(
            generation_schema,
            question,
            mode,
            feedback=feedback,
            model=model,
            model_path=model_path,
            config=config,
            extra_context=extra_context,
        )

    history: list[Attempt] = []
    feedback: str | None = None
    total_attempts = max_retries + 1

    for attempt_number in range(1, total_attempts + 1):
        try:
            sql = call_generate(feedback)
        except InferenceError as exc:
            error_text = f"generation failed: {exc}"
            history.append(
                Attempt(
                    attempt=attempt_number,
                    sql="",
                    ok=False,
                    reason=error_text,
                    error=error_text,
                    feedback_to_model=error_text,
                )
            )
            feedback = error_text + " Output ONLY one safe SQLite SELECT query."
            continue

        if sql.strip().upper() == UNANSWERABLE:
            history.append(
                Attempt(attempt=attempt_number, sql=sql, ok=False, reason=UNANSWERABLE)
            )
            return RetryResult(
                ok=False,
                sql=sql,
                reason=UNANSWERABLE,
                attempts=attempt_number,
                history=history,
                result=None,
            )

        verdict = validate(sql, schema)
        if not verdict.ok:
            feedback = _feedback_rejection(verdict)
            history.append(
                Attempt(
                    attempt=attempt_number,
                    sql=sql,
                    ok=False,
                    reason=verdict.reason,
                    hallucinated_identifiers=list(verdict.hallucinated_identifiers),
                    feedback_to_model=feedback,
                )
            )
            continue

        try:
            execute_kwargs: dict[str, Any] = {
                "timeout_seconds": timeout_seconds,
                "row_cap": row_cap,
                "rows_per_table": rows_per_table,
                "seed": seed,
            }
            if hint_sql is not None:
                execute_kwargs["hint_sql"] = hint_sql
            execution = run_execution(sql, schema, **execute_kwargs)
        except (UnsafeSQLError, SQLiteExecutionError, SQLiteTimeoutError) as exc:
            error_text = str(exc)
            feedback = _feedback_execution(sql, error_text)
            history.append(
                Attempt(
                    attempt=attempt_number,
                    sql=sql,
                    ok=False,
                    reason=error_text,
                    error=error_text,
                    feedback_to_model=feedback,
                )
            )
            continue

        history.append(
            Attempt(
                attempt=attempt_number,
                sql=sql,
                ok=True,
                reason="OK",
            )
        )
        return RetryResult(
            ok=True,
            sql=sql,
            reason="OK",
            attempts=attempt_number,
            history=history,
            result=execution,
        )

    last = history[-1] if history else Attempt(attempt=0, sql="", ok=False, reason="no attempts")
    return RetryResult(
        ok=False,
        sql=last.sql,
        reason=f"failed after {total_attempts} attempts: {last.reason}",
        attempts=total_attempts,
        history=history,
        result=None,
    )
