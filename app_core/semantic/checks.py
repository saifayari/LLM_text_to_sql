"""Non-blocking semantic checks for generated SQL.

Structural safety remains the responsibility of :mod:`app_core.guardrails`.
These checks only add advisory warnings when the generated query appears not to
use the linked tables or the columns required by a matched business definition.
They never block execution and never claim semantic correctness.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import sqlglot
from sqlglot import exp

from app_core.semantic.linking import LinkedSchema
from app_core.semantic.metadata import (
    SemanticMetadata,
    empty_metadata,
    normalize_identifier,
)

UNANSWERABLE = "UNANSWERABLE"


@dataclass(frozen=True)
class SemanticCheckResult:
    """Advisory semantic-check output."""

    warnings: tuple[str, ...] = ()
    tables: tuple[str, ...] = ()
    columns: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable form."""
        return {
            "warnings": list(self.warnings),
            "tables": list(self.tables),
            "columns": list(self.columns),
        }


def _sql_identifiers(sql: str) -> tuple[set[str], set[str], bool]:
    """Return used tables, used columns and whether a star was selected."""
    statement = sqlglot.parse_one(sql, read="sqlite")
    tables = {
        normalize_identifier(table.name)
        for table in statement.find_all(exp.Table)
        if normalize_identifier(table.name)
    }
    cte_names = {
        normalize_identifier(cte.alias_or_name)
        for cte in statement.find_all(exp.CTE)
        if normalize_identifier(cte.alias_or_name)
    }
    tables.difference_update(cte_names)
    columns = {
        normalize_identifier(column.name)
        for column in statement.find_all(exp.Column)
        if normalize_identifier(column.name) and normalize_identifier(column.name) != "*"
    }
    star = any(
        normalize_identifier(column.name) == "*" for column in statement.find_all(exp.Column)
    ) or any(
        not isinstance(star_node.parent, exp.Count) for star_node in statement.find_all(exp.Star)
    )
    return tables, columns, star


def check_semantic_sql(
    sql: str,
    linked: LinkedSchema | None,
    metadata: SemanticMetadata | None = None,
) -> SemanticCheckResult:
    """Return advisory warnings for one generated SQL query.

    Args:
        sql: Generated SQL. ``UNANSWERABLE`` returns an empty result.
        linked: Linked schema used to build the prompt, or ``None``.
        metadata: Semantic metadata used for the request.

    Returns:
        :class:`SemanticCheckResult`; warnings are never raised as errors.
    """
    text = (sql or "").strip()
    if not text or text.upper() == UNANSWERABLE:
        return SemanticCheckResult()

    try:
        tables, columns, star = _sql_identifiers(text)
    except Exception as exc:
        return SemanticCheckResult(
            warnings=(f"Semantic checks could not parse the generated SQL: {exc}",)
        )

    warnings: list[str] = []
    selected_tables = {normalize_identifier(table) for table in (linked.tables if linked else ())}
    if linked is not None and selected_tables and not linked.fallback:
        if not tables.intersection(selected_tables):
            warnings.append(
                "SQL does not reference any table selected by schema linking "
                f"({', '.join(linked.tables)})."
            )
        outside = sorted(tables.difference(selected_tables))
        if outside:
            warnings.append(
                "SQL references table(s) outside the linked prompt subset: "
                + ", ".join(outside)
                + "."
            )

    semantic = metadata or empty_metadata()
    if linked is not None:
        for name in linked.matched_definitions:
            definition = semantic.business_definition(name)
            if definition is None:
                continue
            missing_tables = [
                table
                for table in definition.required_tables
                if normalize_identifier(table) not in tables
            ]
            if missing_tables:
                warnings.append(
                    f"Business definition {definition.name!r} expects table(s): "
                    + ", ".join(missing_tables)
                    + "."
                )
            if star:
                continue
            missing_columns: list[str] = []
            for required in definition.required_columns:
                text_value = str(required).strip()
                if "." in text_value:
                    _table_name, column_name = text_value.split(".", 1)
                else:
                    column_name = text_value
                if normalize_identifier(column_name) not in columns:
                    missing_columns.append(text_value)
            if missing_columns:
                warnings.append(
                    f"Business definition {definition.name!r} expects column(s): "
                    + ", ".join(missing_columns)
                    + "."
                )

    return SemanticCheckResult(
        warnings=tuple(dict.fromkeys(warnings)),
        tables=tuple(sorted(tables)),
        columns=tuple(sorted(columns)),
    )
