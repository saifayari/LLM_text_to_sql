"""Compact business context for the SQL generation prompt.

The context is intentionally short. It is appended after the linked DDL and
before the question; the original prompt is unchanged when no context is passed.
"""

from __future__ import annotations

from app_core.semantic.linking import LinkedSchema
from app_core.semantic.metadata import (
    ColumnMetadata,
    SemanticMetadata,
    empty_metadata,
)

_DEFAULT_MAX_CHARS = 2400
_DEFAULT_MAX_COLUMNS_PER_TABLE = 8
_DEFAULT_MAX_SAMPLE_VALUES = 4


def _one_line(value: str, *, limit: int = 240) -> str:
    text = " ".join(str(value or "").split())
    if len(text) > limit:
        return text[: limit - 3].rstrip() + "..."
    return text


def _sample_text(column: ColumnMetadata, max_values: int) -> str:
    values = [value for value in column.sample_values if value][:max_values]
    if not values:
        return ""
    return ", ".join(_one_line(value, limit=40) for value in values)


def _columns_for_context(
    linked: LinkedSchema,
    table_name: str,
    max_columns: int,
) -> tuple[str, ...]:
    matched = list(linked.matched_columns.get(table_name, ()))
    all_columns = list(linked.columns.get(table_name, ()))
    ordered = list(dict.fromkeys(matched + all_columns))
    return tuple(ordered[:max_columns])


def _column_line(
    column: ColumnMetadata,
    max_sample_values: int,
    *,
    table_name: str = "",
) -> str:
    full_name = f"{table_name}.{column.name}" if table_name else column.name
    parts: list[str] = [f"- {full_name}"]
    if column.type_name:
        parts.append(f" ({column.type_name})")
    description = column.description or column.business_meaning
    if description:
        parts.append(f": {_one_line(description)}")
    details: list[str] = []
    if column.synonyms:
        details.append(
            "synonyms: "
            + ", ".join(_one_line(item, limit=40) for item in column.synonyms)
        )
    samples = _sample_text(column, max_sample_values)
    if samples:
        details.append("examples: " + samples)
    if column.value_aliases:
        aliases = "; ".join(
            f"{_one_line(key, limit=30)} -> "
            + ", ".join(_one_line(alias, limit=30) for alias in values)
            for key, values in list(column.value_aliases.items())[:2]
        )
        if aliases:
            details.append("value aliases: " + aliases)
    if details:
        parts.append(" [" + "; ".join(details) + "]")
    return "".join(parts)


def _relationship_line(relationship: object) -> str:
    join_condition = getattr(relationship, "join_condition", "") or (
        f"{getattr(relationship, 'from_table', '')}."
        f"{getattr(relationship, 'from_column', '')} = "
        f"{getattr(relationship, 'to_table', '')}."
        f"{getattr(relationship, 'to_column', '')}"
    )
    description = _one_line(getattr(relationship, "description", ""))
    if description:
        return f"- {join_condition} ({description})"
    return f"- {join_condition}"


def build_semantic_context(
    linked: LinkedSchema,
    metadata: SemanticMetadata | None = None,
    *,
    max_chars: int = _DEFAULT_MAX_CHARS,
    max_columns_per_table: int = _DEFAULT_MAX_COLUMNS_PER_TABLE,
    max_sample_values: int = _DEFAULT_MAX_SAMPLE_VALUES,
) -> str:
    """Render a compact, deterministic business-context block.

    Args:
        linked: Result of schema linking.
        metadata: Optional semantic metadata. When omitted, only relationships
            present in ``linked`` are rendered.
        max_chars: Hard character cap for the prompt block.
        max_columns_per_table: Maximum columns described per table.
        max_sample_values: Maximum sample values shown per column.

    Returns:
        A short text block, or an empty string when there is nothing useful.
    """
    if max_chars < 1:
        raise ValueError("max_chars must be >= 1")
    if max_columns_per_table < 1:
        raise ValueError("max_columns_per_table must be >= 1")
    if max_sample_values < 1:
        raise ValueError("max_sample_values must be >= 1")

    semantic = metadata or empty_metadata()
    table_lines: list[str] = []
    column_lines: list[str] = []

    for table_name in linked.tables:
        table = semantic.table(table_name)
        if table is None:
            continue
        header = f"- {table.name}"
        description = table.description or table.purpose
        if description:
            header += f": {_one_line(description)}"
        table_lines.append(header)
        if table.purpose and table.purpose != description:
            table_lines.append(f"  Purpose: {_one_line(table.purpose)}")
        if table.synonyms:
            table_lines.append(
                "  Synonyms: "
                + ", ".join(_one_line(item, limit=40) for item in table.synonyms)
            )

        for column_name in _columns_for_context(
            linked,
            table_name,
            max_columns_per_table,
        ):
            column = semantic.column(table_name, column_name)
            if column is None:
                continue
            column_lines.append(
                "  " + _column_line(
                    column,
                    max_sample_values,
                    table_name=table_name,
                )
            )

    lines: list[str] = ["Dialect: SQLite."]
    lines.extend(table_lines)

    if linked.relationships:
        lines.append("Relationships:")
        for relationship in linked.relationships:
            lines.append("  " + _relationship_line(relationship))

    if linked.matched_definitions:
        lines.append("Business definitions:")
        for name in linked.matched_definitions:
            definition = semantic.business_definition(name)
            if definition is None:
                continue
            text = f"- {definition.name}: {_one_line(definition.definition)}"
            requirements: list[str] = []
            if definition.required_tables:
                requirements.append(
                    "tables: "
                    + ", ".join(
                        _one_line(item, limit=40) for item in definition.required_tables
                    )
                )
            if definition.required_columns:
                requirements.append(
                    "columns: "
                    + ", ".join(
                        _one_line(item, limit=40) for item in definition.required_columns
                    )
                )
            if definition.expression:
                requirements.append(
                    "expression: " + _one_line(definition.expression, limit=120)
                )
            if requirements:
                text += " [" + "; ".join(requirements) + "]"
            lines.append(text)

    if column_lines:
        lines.append("Columns:")
        lines.extend(column_lines)

    if len(lines) <= 1:
        return ""

    text = "\n".join(lines)
    if len(text) <= max_chars:
        return text

    suffix = "\n... (context truncated)"
    budget = max(1, max_chars - len(suffix))
    shortened = text[:budget].rsplit("\n", 1)[0].rstrip()
    return shortened + suffix


def context_terms(linked: LinkedSchema, metadata: SemanticMetadata | None = None) -> list[str]:
    """Return the matched terms/definitions used by the context block.

    This is useful for UI transparency and tests; it does not build prompt text.
    """
    terms: list[str] = list(linked.matched_terms)
    if metadata is not None:
        for name in linked.matched_definitions:
            definition = metadata.business_definition(name)
            if definition is not None and definition.name not in terms:
                terms.append(definition.name)
    return terms
