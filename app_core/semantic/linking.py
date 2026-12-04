"""Deterministic schema linking and context retrieval.

The linker receives the full DDL and optional semantic metadata, then returns
the smallest useful table subset for the model prompt. It is intentionally
lightweight: keyword matching, synonyms, sample values, a stdlib fuzzy score and
foreign-key expansion. No vector database or external service is required.

The full DDL must still be used for SQL validation and execution. The linked
subset is a prompt optimisation, not a security boundary.
"""

from __future__ import annotations

import re
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Any

from app_core.semantic.metadata import (
    BusinessDefinition,
    RelationshipMetadata,
    SemanticMetadata,
    empty_metadata,
    normalize_identifier,
    normalize_term,
)

_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)

# Grammatical words only. Domain words such as "inventory", "supplier", "value"
# must never be filtered here.
_STOPWORDS = {
    "a",
    "an",
    "all",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "can",
    "data",
    "did",
    "display",
    "do",
    "does",
    "each",
    "every",
    "find",
    "for",
    "from",
    "get",
    "give",
    "had",
    "has",
    "have",
    "how",
    "in",
    "is",
    "it",
    "its",
    "list",
    "many",
    "me",
    "much",
    "of",
    "on",
    "or",
    "please",
    "records",
    "return",
    "row",
    "rows",
    "show",
    "that",
    "the",
    "these",
    "this",
    "those",
    "to",
    "was",
    "were",
    "what",
    "when",
    "where",
    "which",
    "who",
    "with",
    "you",
}

_TABLE_WEIGHT = 6.0
_TABLE_SYNONYM_WEIGHT = 5.0
_TABLE_TOKEN_WEIGHT = 2.0
_COLUMN_WEIGHT = 4.0
_COLUMN_SYNONYM_WEIGHT = 3.5
_COLUMN_TOKEN_WEIGHT = 1.5
_SAMPLE_WEIGHT = 5.0
_DEFINITION_WEIGHT = 8.0
_FUZZY_WEIGHT = 0.55


@dataclass(frozen=True)
class LinkerConfig:
    """Thresholds for deterministic schema linking."""

    max_tables: int = 6
    min_table_score: float = 3.0
    relative_score: float = 0.75
    fuzzy_threshold: float = 0.86

    def __post_init__(self) -> None:
        if self.max_tables < 1:
            raise ValueError("max_tables must be >= 1")
        if self.min_table_score < 0:
            raise ValueError("min_table_score must be >= 0")
        if not 0 <= self.relative_score <= 1:
            raise ValueError("relative_score must be between 0 and 1")
        if not 0 <= self.fuzzy_threshold <= 1:
            raise ValueError("fuzzy_threshold must be between 0 and 1")


@dataclass(frozen=True)
class LinkedSchema:
    """The result of schema linking."""

    question: str
    ddl: str
    tables: tuple[str, ...] = ()
    columns: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    matched_columns: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    relationships: tuple[RelationshipMetadata, ...] = ()
    matched_terms: tuple[str, ...] = ()
    matched_definitions: tuple[str, ...] = ()
    table_scores: Mapping[str, float] = field(default_factory=dict)
    column_scores: Mapping[str, float] = field(default_factory=dict)
    fallback: bool = False
    fallback_reason: str = ""
    warnings: tuple[str, ...] = ()

    @property
    def table_count(self) -> int:
        """Number of tables in the prompt subset."""
        return len(self.tables)

    @property
    def column_count(self) -> int:
        """Number of columns in the prompt subset."""
        return sum(len(values) for values in self.columns.values())

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable form for the UI and evaluation traces."""
        return {
            "question": self.question,
            "tables": list(self.tables),
            "columns": {key: list(value) for key, value in self.columns.items()},
            "matched_columns": {key: list(value) for key, value in self.matched_columns.items()},
            "relationships": [item.to_dict() for item in self.relationships],
            "matched_terms": list(self.matched_terms),
            "matched_definitions": list(self.matched_definitions),
            "table_scores": dict(self.table_scores),
            "column_scores": dict(self.column_scores),
            "fallback": self.fallback,
            "fallback_reason": self.fallback_reason,
            "warnings": list(self.warnings),
            "table_count": self.table_count,
            "column_count": self.column_count,
        }


@dataclass(frozen=True)
class _Term:
    text: str
    weight: float
    kind: str
    table: str = ""
    column: str = ""
    definition: str = ""
    display: str = ""

    @property
    def norm(self) -> str:
        return normalize_term(self.text)

    @property
    def tokens(self) -> tuple[str, ...]:
        return _all_tokens(self.text)


def _all_tokens(text: str) -> tuple[str, ...]:
    return tuple(token for token in _TOKEN_RE.findall((text or "").lower()) if token)


def _tokens(text: str) -> tuple[str, ...]:
    return tuple(token for token in _all_tokens(text) if token and token not in _STOPWORDS)


def _phrase_in(question: str, term: str) -> bool:
    """Word-boundary phrase match after normalisation."""
    if not question or not term:
        return False
    if question == term:
        return True
    pattern = r"(?<!\w)" + re.escape(term) + r"(?!\w)"
    return re.search(pattern, question) is not None


def _token_key(token: str) -> str:
    """A tiny plural-insensitive key; no stemming package required."""
    if len(token) > 3 and token.endswith("s"):
        return token[:-1]
    return token


def _fuzzy_ratio(term: str, question_tokens: tuple[str, ...], threshold: float) -> float:
    """Best stdlib fuzzy ratio between term tokens and question tokens."""
    best = 0.0
    for term_token in _all_tokens(term):
        if len(term_token) < 4:
            continue
        for question_token in question_tokens:
            if len(question_token) < 4:
                continue
            ratio = SequenceMatcher(None, term_token, question_token).ratio()
            if ratio >= threshold and ratio > best:
                best = ratio
    return best


def _match_weight(
    term: _Term,
    question_norm: str,
    question_tokens: tuple[str, ...],
    config: LinkerConfig,
) -> tuple[float, str]:
    """Return ``(weight_multiplier, match_kind)`` for one term."""
    norm = term.norm
    if not norm:
        return 0.0, ""

    if _phrase_in(question_norm, norm):
        return 1.0, "exact"

    term_tokens = term.tokens
    question_keys = {_token_key(token) for token in question_tokens}
    if len(term_tokens) > 1 and all(_token_key(token) in question_keys for token in term_tokens):
        return 0.85, "partial"

    if len(term_tokens) == 1 and _token_key(term_tokens[0]) in question_keys:
        return 1.0, "token"

    ratio = _fuzzy_ratio(norm, question_tokens, config.fuzzy_threshold)
    if ratio:
        return _FUZZY_WEIGHT * ratio, "fuzzy"

    return 0.0, ""


def _add_term(
    terms: list[_Term],
    seen: set[tuple[str, str, str, str, str]],
    *,
    text: str,
    weight: float,
    kind: str,
    table: str = "",
    column: str = "",
    definition: str = "",
    display: str = "",
) -> None:
    norm = normalize_term(text)
    if not norm:
        return
    key = (
        kind,
        normalize_identifier(table),
        normalize_identifier(column),
        normalize_term(definition),
        norm,
    )
    if key in seen:
        return
    seen.add(key)
    terms.append(
        _Term(
            text=text.strip(),
            weight=weight,
            kind=kind,
            table=table,
            column=column,
            definition=definition,
            display=(display or text).strip(),
        )
    )


def _add_token_terms(
    terms: list[_Term],
    seen: set[tuple[str, str, str, str, str]],
    *,
    text: str,
    weight: float,
    kind: str,
    table: str,
    column: str = "",
) -> None:
    for token in _tokens(text):
        if len(token) < 3:
            continue
        _add_term(
            terms,
            seen,
            text=token,
            weight=weight,
            kind=kind,
            table=table,
            column=column,
            display=token,
        )


def _build_terms(
    specs: list[Any],
    metadata: SemanticMetadata,
) -> list[_Term]:
    """Build the term index from DDL names plus optional metadata."""
    terms: list[_Term] = []
    seen: set[tuple[str, str, str, str, str]] = set()

    for spec in specs:
        table_name = spec.name
        table_metadata = metadata.table(table_name)
        _add_term(
            terms,
            seen,
            text=table_name,
            weight=_TABLE_WEIGHT,
            kind="table",
            table=table_name,
            display=table_name,
        )
        # Token terms are useful for multi-word names such as order_items.
        # Adding them for a single-word name (orders) makes a generic token
        # select every similarly named table.
        if len(_tokens(table_name)) > 1:
            _add_token_terms(
                terms,
                seen,
                text=table_name,
                weight=_TABLE_TOKEN_WEIGHT,
                kind="table",
                table=table_name,
            )
        if table_metadata is not None:
            for synonym in table_metadata.synonyms:
                _add_term(
                    terms,
                    seen,
                    text=synonym,
                    weight=_TABLE_SYNONYM_WEIGHT,
                    kind="table",
                    table=table_name,
                    display=table_name,
                )

        for column in spec.columns:
            column_metadata = (
                table_metadata.columns.get(column.name.lower())
                if table_metadata is not None
                else None
            )
            _add_term(
                terms,
                seen,
                text=column.name,
                weight=_COLUMN_WEIGHT,
                kind="column",
                table=table_name,
                column=column.name,
                display=f"{table_name}.{column.name}",
            )
            _add_token_terms(
                terms,
                seen,
                text=column.name,
                weight=_COLUMN_TOKEN_WEIGHT,
                kind="column",
                table=table_name,
                column=column.name,
            )
            if column_metadata is None:
                continue
            for synonym in column_metadata.synonyms:
                _add_term(
                    terms,
                    seen,
                    text=synonym,
                    weight=_COLUMN_SYNONYM_WEIGHT,
                    kind="column",
                    table=table_name,
                    column=column.name,
                    display=f"{table_name}.{column.name}",
                )
            for value in column_metadata.sample_values:
                _add_sample_value(
                    terms,
                    seen,
                    value=value,
                    table=table_name,
                    column=column.name,
                )
            for canonical, aliases in column_metadata.value_aliases.items():
                _add_sample_value(
                    terms,
                    seen,
                    value=canonical,
                    table=table_name,
                    column=column.name,
                )
                for alias in aliases:
                    _add_term(
                        terms,
                        seen,
                        text=alias,
                        weight=_SAMPLE_WEIGHT,
                        kind="sample",
                        table=table_name,
                        column=column.name,
                        display=canonical,
                    )

    for definition in metadata.business_definitions.values():
        _add_term(
            terms,
            seen,
            text=definition.name,
            weight=_DEFINITION_WEIGHT,
            kind="definition",
            definition=definition.name,
            display=definition.name,
        )
        for synonym in definition.synonyms:
            _add_term(
                terms,
                seen,
                text=synonym,
                weight=_DEFINITION_WEIGHT,
                kind="definition",
                definition=definition.name,
                display=definition.name,
            )

    return terms


def _add_sample_value(
    terms: list[_Term],
    seen: set[tuple[str, str, str, str, str]],
    *,
    value: str,
    table: str,
    column: str,
) -> None:
    text = str(value).strip()
    if len(text) < 2:
        return
    # Numeric sample values are too noisy for keyword matching. Dates and names
    # are still useful.
    numeric = text.replace(".", "", 1).replace("-", "", 1).isdigit()
    if numeric:
        return
    _add_term(
        terms,
        seen,
        text=text,
        weight=_SAMPLE_WEIGHT,
        kind="sample",
        table=table,
        column=column,
        display=text,
    )


def _column_key(table: str, column: str) -> str:
    return f"{normalize_identifier(table)}.{normalize_identifier(column)}"


def _actual_table_name(table: str, specs_by_name: Mapping[str, Any]) -> str | None:
    spec = specs_by_name.get(normalize_identifier(table))
    return spec.name if spec is not None else None


def _build_relationships(
    specs: list[Any],
    metadata: SemanticMetadata,
) -> tuple[list[RelationshipMetadata], dict[str, set[str]]]:
    """Merge metadata relationships with DDL foreign keys."""
    specs_by_name = {normalize_identifier(spec.name): spec for spec in specs}
    relationships: list[RelationshipMetadata] = []
    seen: set[frozenset[tuple[str, str]]] = set()
    adjacency: dict[str, set[str]] = {normalize_identifier(spec.name): set() for spec in specs}

    def add_relationship(relationship: RelationshipMetadata) -> None:
        from_table = _actual_table_name(relationship.from_table, specs_by_name)
        to_table = _actual_table_name(relationship.to_table, specs_by_name)
        if from_table is None or to_table is None:
            return
        from_key = normalize_identifier(from_table)
        to_key = normalize_identifier(to_table)
        if not relationship.from_column or not relationship.to_column:
            return
        key = frozenset(
            {
                (from_key, normalize_identifier(relationship.from_column)),
                (to_key, normalize_identifier(relationship.to_column)),
            }
        )
        if key in seen:
            return
        seen.add(key)
        join_condition = relationship.join_condition or (
            f"{from_table}.{relationship.from_column} = {to_table}.{relationship.to_column}"
        )
        relationships.append(
            RelationshipMetadata(
                from_table=from_table,
                from_column=relationship.from_column,
                to_table=to_table,
                to_column=relationship.to_column,
                description=relationship.description,
                join_condition=join_condition,
            )
        )
        adjacency.setdefault(from_key, set()).add(to_key)
        adjacency.setdefault(to_key, set()).add(from_key)

    for relationship in metadata.relationships:
        add_relationship(relationship)

    for spec in specs:
        for column in spec.columns:
            if not column.references:
                continue
            parent_table, parent_column = column.references
            if not parent_column:
                continue
            add_relationship(
                RelationshipMetadata(
                    from_table=spec.name,
                    from_column=column.name,
                    to_table=parent_table,
                    to_column=parent_column,
                    description="Foreign key from the DDL.",
                )
            )

    return relationships, adjacency


def _shortest_path(
    start: str,
    target: str,
    adjacency: Mapping[str, set[str]],
) -> list[str] | None:
    if start == target:
        return [start]
    queue: deque[tuple[str, list[str]]] = deque([(start, [start])])
    visited = {start}
    while queue:
        node, path = queue.popleft()
        for neighbour in sorted(adjacency.get(node, set())):
            if neighbour in visited:
                continue
            next_path = path + [neighbour]
            if neighbour == target:
                return next_path
            visited.add(neighbour)
            queue.append((neighbour, next_path))
    return None


def _full_link(
    *,
    question: str,
    schema: str,
    specs: list[Any],
    relationships: list[RelationshipMetadata],
    reason: str,
    warnings: tuple[str, ...] = (),
) -> LinkedSchema:
    tables = tuple(spec.name for spec in specs)
    columns = {spec.name: tuple(column.name for column in spec.columns) for spec in specs}
    ddl = "\n\n".join(spec.create_sql for spec in specs) if specs else schema.strip()
    return LinkedSchema(
        question=question,
        ddl=ddl,
        tables=tables,
        columns=columns,
        relationships=tuple(relationships),
        fallback=True,
        fallback_reason=reason,
        warnings=warnings,
    )


class SchemaLinker:
    """Link a natural-language question to relevant tables and columns."""

    def __init__(
        self,
        metadata: SemanticMetadata | None = None,
        *,
        config: LinkerConfig | None = None,
    ) -> None:
        self.metadata = metadata or empty_metadata()
        self.config = config or LinkerConfig()

    def link(
        self,
        question: str,
        schema: str,
        *,
        required_definitions: tuple[str, ...] = (),
    ) -> LinkedSchema:
        """Return a prompt subset, or a safe full-schema fallback.

        ``required_definitions`` lets the caller force business definitions
        selected through clarification into the linked prompt subset. This is
        important because the original question may mention only one side of a
        relationship (for example "best supplier") while the selected
        interpretation needs both tables (supplier inventory value).
        """
        question = (question or "").strip()
        schema = (schema or "").strip()

        if not question:
            return _full_link(
                question=question,
                schema=schema,
                specs=[],
                relationships=[],
                reason="question is empty",
            )

        try:
            from data.fake_db import parse_create_statements

            specs = parse_create_statements(schema)
        except Exception as exc:
            return _full_link(
                question=question,
                schema=schema,
                specs=[],
                relationships=[],
                reason="could not parse schema",
                warnings=(f"schema linking skipped: {exc}",),
            )

        relationships, adjacency = _build_relationships(specs, self.metadata)
        specs_by_name = {normalize_identifier(spec.name): spec for spec in specs}
        terms = _build_terms(specs, self.metadata)
        question_norm = normalize_term(question)
        question_tokens = _tokens(question)

        table_scores: dict[str, float] = {}
        column_scores: dict[str, float] = {}
        matched_terms: list[str] = []
        matched_terms_seen: set[str] = set()
        matched_definitions: list[str] = []
        matched_definitions_seen: set[str] = set()
        direct_tables: set[str] = set()
        required_tables: set[str] = set()
        strong_tables: set[str] = set()
        strong_columns: set[str] = set()

        def record_term(display: str) -> None:
            if display and display not in matched_terms_seen:
                matched_terms_seen.add(display)
                matched_terms.append(display)

        def add_table_score(table: str, amount: float) -> None:
            key = normalize_identifier(table)
            table_scores[key] = table_scores.get(key, 0.0) + amount

        def add_column_score(table: str, column: str, amount: float) -> None:
            key = _column_key(table, column)
            column_scores[key] = column_scores.get(key, 0.0) + amount

        def add_definition(definition: BusinessDefinition, amount: float) -> None:
            if definition.name in matched_definitions_seen:
                return
            matched_definitions_seen.add(definition.name)
            matched_definitions.append(definition.name)
            record_term(definition.name)
            for table_name in definition.required_tables:
                if normalize_identifier(table_name) in specs_by_name:
                    table_key = normalize_identifier(table_name)
                    required_tables.add(table_key)
                    strong_tables.add(table_key)
                    add_table_score(table_name, amount)
            for column_name in definition.required_columns:
                for table_key, column_key in _resolve_required_column(
                    column_name,
                    definition.required_tables,
                    specs_by_name,
                ):
                    add_table_score(table_key, amount * 0.5)
                    add_column_score(table_key, column_key, amount * 0.8)
                    strong_columns.add(_column_key(table_key, column_key))

        for term in terms:
            multiplier, match_kind = _match_weight(
                term,
                question_norm,
                question_tokens,
                self.config,
            )
            if multiplier <= 0:
                continue
            # Definitions are business contracts: a fuzzy typo must not invent
            # a metric. Exact phrases and full synonym token matches are safe.
            if term.kind == "definition" and match_kind == "fuzzy":
                continue
            amount = term.weight * multiplier
            record_term(term.display)
            if term.kind == "table":
                add_table_score(term.table, amount)
                if match_kind == "exact":
                    table_key = normalize_identifier(term.table)
                    direct_tables.add(table_key)
                    strong_tables.add(table_key)
                elif match_kind != "fuzzy":
                    strong_tables.add(normalize_identifier(term.table))
            elif term.kind == "column":
                add_table_score(term.table, amount * 0.6)
                add_column_score(term.table, term.column, amount)
                if match_kind != "fuzzy":
                    strong_tables.add(normalize_identifier(term.table))
                    strong_columns.add(_column_key(term.table, term.column))
            elif term.kind == "sample":
                add_table_score(term.table, amount * 0.8)
                add_column_score(term.table, term.column, amount)
                if match_kind != "fuzzy":
                    strong_tables.add(normalize_identifier(term.table))
                    strong_columns.add(_column_key(term.table, term.column))
            elif term.kind == "definition":
                definition = self.metadata.business_definition(term.definition)
                if definition is not None:
                    add_definition(definition, amount)

        # A clarification selection is an explicit user decision. Its business
        # definition must contribute the tables/columns needed to answer it,
        # even when the original question only matched one side of a join.
        for definition_name in required_definitions:
            definition = self.metadata.business_definition(definition_name)
            if definition is not None:
                add_definition(definition, _DEFINITION_WEIGHT)

        if not table_scores:
            return _full_link(
                question=question,
                schema=schema,
                specs=specs,
                relationships=relationships,
                reason="no schema term matched the question",
                warnings=("No strong schema match; using the full schema.",),
            )

        top_score = max(table_scores.values())
        threshold = max(
            self.config.min_table_score,
            top_score * self.config.relative_score,
        )
        optional_tables = {
            table_key
            for table_key, score in table_scores.items()
            if score >= threshold and table_key in specs_by_name and table_key in strong_tables
        }
        must_include = {
            table_key
            for table_key in (direct_tables | required_tables)
            if table_key in specs_by_name
        }
        warnings: list[str] = []
        if not optional_tables and not must_include:
            return _full_link(
                question=question,
                schema=schema,
                specs=specs,
                relationships=relationships,
                reason="table scores were below the linking threshold",
                warnings=("No strong schema match; using the full schema.",),
            )
        if len(must_include) > self.config.max_tables:
            return _full_link(
                question=question,
                schema=schema,
                specs=specs,
                relationships=relationships,
                reason="explicitly matched tables exceed max_tables",
                warnings=(
                    "Explicitly matched tables exceed the configured limit; using the full schema.",
                ),
            )

        ordered_must = sorted(
            must_include,
            key=lambda key: (-table_scores.get(key, 0.0), list(specs_by_name).index(key)),
        )
        ordered_optional = sorted(
            (key for key in optional_tables if key not in must_include),
            key=lambda key: (-table_scores[key], list(specs_by_name).index(key)),
        )
        remaining = self.config.max_tables - len(ordered_must)
        selected = ordered_must + ordered_optional[:remaining]
        if len(ordered_optional) > remaining:
            warnings.append(f"Schema linking kept the top {self.config.max_tables} tables.")

        if len(selected) > 1:
            expanded = set(selected)
            for index, left in enumerate(selected):
                for right in selected[index + 1 :]:
                    path = _shortest_path(left, right, adjacency)
                    if path is None:
                        warnings.append(
                            f"No relationship path found between "
                            f"{specs_by_name[left].name} and {specs_by_name[right].name}."
                        )
                        continue
                    expanded.update(path)
            if len(expanded) > self.config.max_tables:
                return _full_link(
                    question=question,
                    schema=schema,
                    specs=specs,
                    relationships=relationships,
                    reason="relationship expansion exceeded max_tables",
                    warnings=tuple(warnings),
                )
            selected = sorted(
                expanded,
                key=lambda key: (-table_scores.get(key, 0.0), list(specs_by_name).index(key)),
            )

        selected_specs = [specs_by_name[key] for key in selected]
        selected_lower = {normalize_identifier(spec.name) for spec in selected_specs}
        selected_relationships = [
            relationship
            for relationship in relationships
            if normalize_identifier(relationship.from_table) in selected_lower
            and normalize_identifier(relationship.to_table) in selected_lower
        ]

        columns = {
            spec.name: tuple(column.name for column in spec.columns) for spec in selected_specs
        }
        matched_columns: dict[str, tuple[str, ...]] = {}
        for spec in selected_specs:
            selected_names: list[str] = []
            for column in spec.columns:
                key = _column_key(spec.name, column.name)
                if key in strong_columns:
                    selected_names.append(column.name)
            for relationship in selected_relationships:
                if normalize_identifier(relationship.from_table) == normalize_identifier(spec.name):
                    selected_names.append(relationship.from_column)
                if normalize_identifier(relationship.to_table) == normalize_identifier(spec.name):
                    selected_names.append(relationship.to_column)
            matched_columns[spec.name] = tuple(dict.fromkeys(selected_names))

        ddl = "\n\n".join(spec.create_sql for spec in selected_specs)
        table_scores_display = {
            spec.name: round(table_scores.get(normalize_identifier(spec.name), 0.0), 3)
            for spec in selected_specs
        }
        column_scores_display = {
            key: round(value, 3)
            for key, value in column_scores.items()
            if key.split(".", 1)[0] in selected_lower
        }

        return LinkedSchema(
            question=question,
            ddl=ddl,
            tables=tuple(spec.name for spec in selected_specs),
            columns=columns,
            matched_columns=matched_columns,
            relationships=tuple(selected_relationships),
            matched_terms=tuple(matched_terms),
            matched_definitions=tuple(matched_definitions),
            table_scores=table_scores_display,
            column_scores=column_scores_display,
            warnings=tuple(warnings),
        )


def _resolve_required_column(
    column_name: str,
    required_tables: tuple[str, ...],
    specs_by_name: Mapping[str, Any],
) -> list[tuple[str, str]]:
    """Resolve a metadata required-column to ``(table, column)`` pairs."""
    text = column_name.strip()
    if not text:
        return []
    if "." in text:
        table_name, column_part = text.split(".", 1)
        spec = specs_by_name.get(normalize_identifier(table_name))
        if spec is None:
            return []
        actual = _find_column(spec, column_part)
        return [(spec.name, actual)] if actual else []

    tables = [
        specs_by_name[normalize_identifier(name)]
        for name in required_tables
        if normalize_identifier(name) in specs_by_name
    ]
    if not tables:
        tables = list(specs_by_name.values())
    resolved: list[tuple[str, str]] = []
    for spec in tables:
        actual = _find_column(spec, text)
        if actual:
            resolved.append((spec.name, actual))
    return resolved


def _find_column(spec: Any, name: str) -> str | None:
    key = normalize_identifier(name)
    for column in spec.columns:
        if normalize_identifier(column.name) == key:
            return column.name
    return None


def link_schema(
    question: str,
    schema: str,
    metadata: SemanticMetadata | None = None,
    *,
    config: LinkerConfig | None = None,
    required_definitions: tuple[str, ...] = (),
) -> LinkedSchema:
    """Convenience wrapper around :class:`SchemaLinker`."""
    return SchemaLinker(metadata=metadata, config=config).link(
        question,
        schema,
        required_definitions=required_definitions,
    )
