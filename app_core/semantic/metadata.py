"""Semantic metadata for business-aware Text2SQL.

The metadata layer is deliberately small and dependency-free (JSON only). It
describes tables, columns, relationships, business definitions and ambiguity
rules without changing the existing DDL-based guardrails.

The loader validates the *structure* of a metadata file. It never connects to a
live database: sample values are curated in the file. A separate
:func:`validate_against_schema` pass reports stale metadata without making the
application unusable.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

MetadataValue = str | int | float | bool


class MetadataError(ValueError):
    """Raised when a metadata document is structurally invalid."""


@dataclass(frozen=True)
class MetadataIssue:
    """A non-fatal metadata/schema mismatch (or a validation warning)."""

    level: str
    path: str
    message: str

    def to_dict(self) -> dict[str, str]:
        """JSON-serialisable form."""
        return {"level": self.level, "path": self.path, "message": self.message}


@dataclass(frozen=True)
class ColumnMetadata:
    """Business description of one column."""

    name: str
    type_name: str = ""
    description: str = ""
    business_meaning: str = ""
    synonyms: tuple[str, ...] = ()
    sample_values: tuple[str, ...] = ()
    value_aliases: Mapping[str, tuple[str, ...]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable form."""
        return {
            "type": self.type_name,
            "description": self.description,
            "business_meaning": self.business_meaning,
            "synonyms": list(self.synonyms),
            "sample_values": list(self.sample_values),
            "value_aliases": {
                key: list(values) for key, values in self.value_aliases.items()
            },
        }


@dataclass(frozen=True)
class TableMetadata:
    """Business description of one table."""

    name: str
    description: str = ""
    purpose: str = ""
    synonyms: tuple[str, ...] = ()
    columns: Mapping[str, ColumnMetadata] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable form."""
        return {
            "description": self.description,
            "purpose": self.purpose,
            "synonyms": list(self.synonyms),
            "columns": {
                column.name: column.to_dict() for column in self.columns.values()
            },
        }


@dataclass(frozen=True)
class RelationshipMetadata:
    """A foreign-key or documented join relationship."""

    from_table: str
    from_column: str
    to_table: str
    to_column: str
    description: str = ""
    join_condition: str = ""

    def to_dict(self) -> dict[str, str]:
        """JSON-serialisable form."""
        return {
            "from_table": self.from_table,
            "from_column": self.from_column,
            "to_table": self.to_table,
            "to_column": self.to_column,
            "description": self.description,
            "join_condition": self.join_condition,
        }


@dataclass(frozen=True)
class BusinessDefinition:
    """A documented business term or measure.

    ``expression`` is documentation/context, not arbitrary SQL that the app
    executes. It can describe a rule such as ``quantity * unit_price``.
    """

    name: str
    definition: str = ""
    synonyms: tuple[str, ...] = ()
    required_tables: tuple[str, ...] = ()
    required_columns: tuple[str, ...] = ()
    expression: str = ""

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable form."""
        return {
            "definition": self.definition,
            "synonyms": list(self.synonyms),
            "required_tables": list(self.required_tables),
            "required_columns": list(self.required_columns),
            "expression": self.expression,
        }


@dataclass(frozen=True)
class AmbiguityOption:
    """One possible interpretation of an ambiguous question."""

    label: str
    definition: str

    def to_dict(self) -> dict[str, str]:
        """JSON-serialisable form."""
        return {"label": self.label, "definition": self.definition}


@dataclass(frozen=True)
class AmbiguityRule:
    """Metadata-driven clarification rule."""

    name: str
    terms: tuple[str, ...]
    question: str
    options: tuple[AmbiguityOption, ...] = ()
    requires_definition: bool = True

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable form."""
        return {
            "terms": list(self.terms),
            "question": self.question,
            "options": [option.to_dict() for option in self.options],
            "requires_definition": self.requires_definition,
        }


@dataclass(frozen=True)
class SemanticMetadata:
    """Validated semantic metadata for one database."""

    version: int = 1
    database: str = ""
    dialect: str = "sqlite"
    tables: Mapping[str, TableMetadata] = field(default_factory=dict)
    relationships: tuple[RelationshipMetadata, ...] = ()
    business_definitions: Mapping[str, BusinessDefinition] = field(default_factory=dict)
    ambiguities: Mapping[str, AmbiguityRule] = field(default_factory=dict)
    source_path: str | None = None

    def table(self, name: str) -> TableMetadata | None:
        """Find a table by name, case-insensitively."""
        key = normalize_identifier(name)
        if not key:
            return None
        direct = self.tables.get(key)
        if direct is not None:
            return direct
        for candidate in self.tables.values():
            if normalize_identifier(candidate.name) == key:
                return candidate
        return None

    def column(self, table: str, column: str) -> ColumnMetadata | None:
        """Find a column by table/column name, case-insensitively."""
        table_metadata = self.table(table)
        if table_metadata is None:
            return None
        key = normalize_identifier(column)
        direct = table_metadata.columns.get(key)
        if direct is not None:
            return direct
        for candidate in table_metadata.columns.values():
            if normalize_identifier(candidate.name) == key:
                return candidate
        return None

    def business_definition(self, term: str) -> BusinessDefinition | None:
        """Resolve a business term or synonym to a documented definition."""
        key = normalize_term(term)
        if not key:
            return None
        for name, definition in self.business_definitions.items():
            if normalize_term(name) == key or normalize_term(definition.name) == key:
                return definition
            if key in {normalize_term(synonym) for synonym in definition.synonyms}:
                return definition
        return None

    def ambiguity(self, term: str) -> AmbiguityRule | None:
        """Resolve an ambiguity rule by name or trigger phrase."""
        key = normalize_term(term)
        if not key:
            return None
        for name, rule in self.ambiguities.items():
            if normalize_term(name) == key or normalize_term(rule.name) == key:
                return rule
            if key in {normalize_term(trigger) for trigger in rule.terms}:
                return rule
        return None

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable form (round-trippable through the loader)."""
        return {
            "version": self.version,
            "database": self.database,
            "dialect": self.dialect,
            "tables": {table.name: table.to_dict() for table in self.tables.values()},
            "relationships": [item.to_dict() for item in self.relationships],
            "business_definitions": {
                name: definition.to_dict()
                for name, definition in self.business_definitions.items()
            },
            "ambiguities": {
                name: rule.to_dict() for name, rule in self.ambiguities.items()
            },
        }


def empty_metadata() -> SemanticMetadata:
    """Return an empty metadata object for schema-only fallback behaviour."""
    return SemanticMetadata()


def normalize_identifier(value: Any) -> str:
    """Normalise a SQL identifier for case-insensitive lookup."""
    return str(value or "").strip().lower()


def normalize_term(value: Any) -> str:
    """Normalise a natural-language term for exact/synonym matching."""
    text = str(value or "").strip().lower()
    text = text.replace("_", " ").replace("-", " ")
    return re.sub(r"\s+", " ", text).strip()


def _require_mapping(value: Any, path: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise MetadataError(f"{path} must be a JSON object")
    return value


def _optional_text(value: Any, path: str, default: str = "") -> str:
    if value is None:
        return default
    if not isinstance(value, str):
        raise MetadataError(f"{path} must be a string")
    return value.strip()


def _text_tuple(value: Any, path: str) -> tuple[str, ...]:
    """Accept a string or a list of strings, preserving order and deduplicating."""
    if value is None:
        return ()
    if isinstance(value, str):
        items: list[Any] = [value]
    elif isinstance(value, (list, tuple)):
        items = list(value)
    else:
        raise MetadataError(f"{path} must be a string or a list of strings")

    result: list[str] = []
    seen: set[str] = set()
    for index, item in enumerate(items):
        if not isinstance(item, str):
            raise MetadataError(f"{path}[{index}] must be a string")
        text = item.strip()
        key = normalize_term(text)
        if text and key not in seen:
            seen.add(key)
            result.append(text)
    return tuple(result)


def _scalar_strings(value: Any, path: str) -> tuple[str, ...]:
    """Accept one scalar or a list of scalars; store display strings."""
    if value is None:
        return ()
    if isinstance(value, (str, int, float, bool)):
        return (str(value),)
    if not isinstance(value, (list, tuple)):
        raise MetadataError(f"{path} must be a scalar or a list of scalars")

    result: list[str] = []
    for index, item in enumerate(value):
        if isinstance(item, (dict, list, tuple)) or item is None:
            raise MetadataError(f"{path}[{index}] must be a scalar")
        if not isinstance(item, (str, int, float, bool)):
            raise MetadataError(f"{path}[{index}] must be a scalar")
        result.append(str(item))
    return tuple(result)


def _column_from_dict(value: Any, name: str, path: str) -> ColumnMetadata:
    data = _require_mapping(value, path)
    type_name = _optional_text(
        data.get("type", data.get("type_name")),
        f"{path}.type",
    )
    description = _optional_text(data.get("description"), f"{path}.description")
    business_meaning = _optional_text(
        data.get("business_meaning", data.get("meaning")),
        f"{path}.business_meaning",
    )
    synonyms = _text_tuple(data.get("synonyms"), f"{path}.synonyms")
    sample_values = _scalar_strings(data.get("sample_values"), f"{path}.sample_values")

    aliases_raw = data.get("value_aliases", {})
    aliases_mapping = _require_mapping(aliases_raw, f"{path}.value_aliases")
    value_aliases: dict[str, tuple[str, ...]] = {}
    for canonical, alternatives in aliases_mapping.items():
        canonical_text = _optional_text(canonical, f"{path}.value_aliases key")
        if not canonical_text:
            raise MetadataError(f"{path}.value_aliases contains an empty key")
        value_aliases[canonical_text] = _text_tuple(
            alternatives,
            f"{path}.value_aliases.{canonical_text}",
        )

    return ColumnMetadata(
        name=name,
        type_name=type_name,
        description=description,
        business_meaning=business_meaning,
        synonyms=synonyms,
        sample_values=sample_values,
        value_aliases=value_aliases,
    )


def _table_from_dict(value: Any, name: str, path: str) -> TableMetadata:
    data = _require_mapping(value, path)
    description = _optional_text(data.get("description"), f"{path}.description")
    purpose = _optional_text(data.get("purpose"), f"{path}.purpose")
    synonyms = _text_tuple(data.get("synonyms"), f"{path}.synonyms")

    columns_raw = data.get("columns", {})
    columns: dict[str, ColumnMetadata] = {}
    if isinstance(columns_raw, Mapping):
        for column_name, column_value in columns_raw.items():
            column_text = _optional_text(column_name, f"{path}.columns key")
            if not column_text:
                raise MetadataError(f"{path}.columns contains an empty key")
            key = normalize_identifier(column_text)
            if key in columns:
                raise MetadataError(f"{path}.columns contains duplicate {column_text!r}")
            columns[key] = _column_from_dict(
                column_value,
                column_text,
                f"{path}.columns.{column_text}",
            )
    elif isinstance(columns_raw, (list, tuple)):
        for index, column_value in enumerate(columns_raw):
            column_data = _require_mapping(
                column_value,
                f"{path}.columns[{index}]",
            )
            column_text = _optional_text(
                column_data.get("name"),
                f"{path}.columns[{index}].name",
            )
            if not column_text:
                raise MetadataError(f"{path}.columns[{index}] needs a name")
            key = normalize_identifier(column_text)
            if key in columns:
                raise MetadataError(f"{path}.columns contains duplicate {column_text!r}")
            columns[key] = _column_from_dict(
                column_data,
                column_text,
                f"{path}.columns[{index}]",
            )
    else:
        raise MetadataError(f"{path}.columns must be an object or a list")

    return TableMetadata(
        name=name,
        description=description,
        purpose=purpose,
        synonyms=synonyms,
        columns=columns,
    )


def _table_items(value: Any, path: str) -> list[tuple[str, Any]]:
    if value is None:
        return []
    if isinstance(value, Mapping):
        items: list[tuple[str, Any]] = []
        for key, item in value.items():
            name = _optional_text(key, f"{path} key")
            if not name:
                raise MetadataError(f"{path} contains an empty key")
            items.append((name, item))
        return items
    if isinstance(value, (list, tuple)):
        items = []
        for index, item in enumerate(value):
            data = _require_mapping(item, f"{path}[{index}]")
            name = _optional_text(data.get("name"), f"{path}[{index}].name")
            if not name:
                raise MetadataError(f"{path}[{index}] needs a name")
            items.append((name, item))
        return items
    raise MetadataError(f"{path} must be an object or a list")


def _relationship_from_dict(value: Any, path: str) -> RelationshipMetadata:
    data = _require_mapping(value, path)
    from_table = _optional_text(data.get("from_table"), f"{path}.from_table")
    from_column = _optional_text(data.get("from_column"), f"{path}.from_column")
    to_table = _optional_text(data.get("to_table"), f"{path}.to_table")
    to_column = _optional_text(data.get("to_column"), f"{path}.to_column")
    for field_name, field_value in (
        ("from_table", from_table),
        ("from_column", from_column),
        ("to_table", to_table),
        ("to_column", to_column),
    ):
        if not field_value:
            raise MetadataError(f"{path}.{field_name} is required")

    return RelationshipMetadata(
        from_table=from_table,
        from_column=from_column,
        to_table=to_table,
        to_column=to_column,
        description=_optional_text(data.get("description"), f"{path}.description"),
        join_condition=_optional_text(
            data.get("join_condition"),
            f"{path}.join_condition",
        ),
    )


def _business_from_dict(value: Any, name: str, path: str) -> BusinessDefinition:
    data = _require_mapping(value, path)
    definition = _optional_text(
        data.get("definition", data.get("description", data.get("business_meaning"))),
        f"{path}.definition",
    )
    return BusinessDefinition(
        name=name,
        definition=definition,
        synonyms=_text_tuple(data.get("synonyms"), f"{path}.synonyms"),
        required_tables=_text_tuple(data.get("required_tables"), f"{path}.required_tables"),
        required_columns=_text_tuple(
            data.get("required_columns"),
            f"{path}.required_columns",
        ),
        expression=_optional_text(
            data.get("expression", data.get("sql_expression")),
            f"{path}.expression",
        ),
    )


def _option_from_dict(value: Any, path: str) -> AmbiguityOption:
    if isinstance(value, str):
        label = value.strip()
        definition = label
    elif isinstance(value, Mapping):
        label = _optional_text(
            value.get("label", value.get("name")),
            f"{path}.label",
        )
        definition = _optional_text(
            value.get("definition", value.get("value", label)),
            f"{path}.definition",
        )
    else:
        raise MetadataError(f"{path} must be a string or an object")

    if not label:
        raise MetadataError(f"{path}.label is required")
    if not definition:
        raise MetadataError(f"{path}.definition is required")
    return AmbiguityOption(label=label, definition=definition)


def _ambiguity_from_dict(value: Any, name: str, path: str) -> AmbiguityRule:
    data = _require_mapping(value, path)
    terms = _text_tuple(data.get("terms", data.get("synonyms")), f"{path}.terms")
    if not terms:
        terms = (name,)
    question = _optional_text(
        data.get("question", data.get("clarification")),
        f"{path}.question",
    )
    if not question:
        question = f"Could you clarify what you mean by {name.replace('_', ' ')}?"
    options_raw = data.get("options", [])
    if options_raw is None:
        options_raw = []
    if not isinstance(options_raw, (list, tuple)):
        raise MetadataError(f"{path}.options must be a list")
    options = tuple(
        _option_from_dict(option, f"{path}.options[{index}]")
        for index, option in enumerate(options_raw)
    )
    requires_definition = data.get("requires_definition", True)
    if not isinstance(requires_definition, bool):
        raise MetadataError(f"{path}.requires_definition must be a boolean")

    return AmbiguityRule(
        name=name,
        terms=terms,
        question=question,
        options=options,
        requires_definition=requires_definition,
    )


def _version_from_value(value: Any) -> int:
    if value is None:
        return 1
    if isinstance(value, bool) or not isinstance(value, int):
        raise MetadataError("version must be an integer")
    if value < 1:
        raise MetadataError("version must be >= 1")
    return value


def metadata_from_dict(
    data: Mapping[str, Any],
    *,
    source_path: str | None = None,
) -> SemanticMetadata:
    """Build a validated :class:`SemanticMetadata` from a JSON-like mapping.

    Unknown keys are ignored so future versions can add fields without breaking
    older deployments. Structural errors raise :class:`MetadataError`.
    """
    root = _require_mapping(data, "metadata")

    tables: dict[str, TableMetadata] = {}
    for name, value in _table_items(root.get("tables", {}), "tables"):
        key = normalize_identifier(name)
        if key in tables:
            raise MetadataError(f"tables contains duplicate table {name!r}")
        tables[key] = _table_from_dict(value, name, f"tables.{name}")

    relationships: list[RelationshipMetadata] = []
    relationships_raw = root.get("relationships", [])
    if relationships_raw is None:
        relationships_raw = []
    if not isinstance(relationships_raw, (list, tuple)):
        raise MetadataError("relationships must be a list")
    for index, item in enumerate(relationships_raw):
        relationships.append(
            _relationship_from_dict(item, f"relationships[{index}]")
        )

    business_definitions: dict[str, BusinessDefinition] = {}
    for name, value in _table_items(
        root.get("business_definitions", {}),
        "business_definitions",
    ):
        key = normalize_term(name)
        if key in business_definitions:
            raise MetadataError(
                f"business_definitions contains duplicate term {name!r}"
            )
        business_definitions[key] = _business_from_dict(
            value,
            name,
            f"business_definitions.{name}",
        )

    ambiguities: dict[str, AmbiguityRule] = {}
    for name, value in _table_items(root.get("ambiguities", {}), "ambiguities"):
        key = normalize_term(name)
        if key in ambiguities:
            raise MetadataError(f"ambiguities contains duplicate rule {name!r}")
        ambiguities[key] = _ambiguity_from_dict(
            value,
            name,
            f"ambiguities.{name}",
        )

    return SemanticMetadata(
        version=_version_from_value(root.get("version")),
        database=_optional_text(root.get("database"), "database"),
        dialect=_optional_text(root.get("dialect"), "dialect", default="sqlite"),
        tables=tables,
        relationships=tuple(relationships),
        business_definitions=business_definitions,
        ambiguities=ambiguities,
        source_path=source_path,
    )


def load_metadata(path: str | Path) -> SemanticMetadata:
    """Load and structurally validate a JSON metadata file."""
    metadata_path = Path(path)
    try:
        raw = metadata_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise MetadataError(f"could not read metadata file {metadata_path}: {exc}") from exc

    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise MetadataError(f"invalid JSON in {metadata_path}: {exc}") from exc

    if not isinstance(data, Mapping):
        raise MetadataError(f"metadata root in {metadata_path} must be a JSON object")
    return metadata_from_dict(data, source_path=str(metadata_path))


def _schema_map(schema: str) -> dict[str, set[str]]:
    """Parse DDL into ``{table: {column, ...}}`` using the existing parser."""
    try:
        from data.fake_db import parse_create_statements
    except ImportError as exc:  # pragma: no cover - repository layout
        raise MetadataError(f"could not import the schema parser: {exc}") from exc

    specs = parse_create_statements(schema)
    return {
        spec.name.lower(): {column.name.lower() for column in spec.columns}
        for spec in specs
    }


def _column_is_known(
    column: str,
    tables: tuple[str, ...],
    schema_map: dict[str, set[str]],
) -> bool:
    text = column.strip().lower()
    if "." in text:
        table, name = text.split(".", 1)
        return name in schema_map.get(table.strip(), set())
    if tables:
        return any(text in schema_map.get(table.lower(), set()) for table in tables)
    return any(text in columns for columns in schema_map.values())


def validate_against_schema(
    metadata: SemanticMetadata,
    schema: str,
) -> list[MetadataIssue]:
    """Report metadata entries that do not match the supplied DDL.

    This is intentionally non-fatal: a stale metadata file should not crash the
    app. The returned issues can be displayed as warnings.
    """
    if not schema or not schema.strip():
        return [
            MetadataIssue(
                "warning",
                "schema",
                "schema is empty; metadata could not be validated",
            )
        ]

    try:
        schema_map = _schema_map(schema)
    except Exception as exc:
        return [
            MetadataIssue(
                "warning",
                "schema",
                f"could not parse schema for metadata validation: {exc}",
            )
        ]

    issues: list[MetadataIssue] = []

    for table in metadata.tables.values():
        table_key = table.name.lower()
        if table_key not in schema_map:
            issues.append(
                MetadataIssue(
                    "warning",
                    f"tables.{table.name}",
                    "table is not present in the supplied schema",
                )
            )
            continue
        for column in table.columns.values():
            if column.name.lower() not in schema_map[table_key]:
                issues.append(
                    MetadataIssue(
                        "warning",
                        f"tables.{table.name}.columns.{column.name}",
                        "column is not present in the supplied schema",
                    )
                )

    for index, relationship in enumerate(metadata.relationships):
        for label, table_name, column_name in (
            ("from", relationship.from_table, relationship.from_column),
            ("to", relationship.to_table, relationship.to_column),
        ):
            table_key = table_name.lower()
            if table_key not in schema_map:
                issues.append(
                    MetadataIssue(
                        "warning",
                        f"relationships[{index}].{label}_table",
                        f"relationship table {table_name!r} is not in the schema",
                    )
                )
            elif column_name.lower() not in schema_map[table_key]:
                issues.append(
                    MetadataIssue(
                        "warning",
                        f"relationships[{index}].{label}_column",
                        f"relationship column {table_name}.{column_name!r} is not in the schema",
                    )
                )

    for definition in metadata.business_definitions.values():
        path = f"business_definitions.{definition.name}"
        for table_name in definition.required_tables:
            if table_name.lower() not in schema_map:
                issues.append(
                    MetadataIssue(
                        "warning",
                        f"{path}.required_tables",
                        f"required table {table_name!r} is not in the schema",
                    )
                )
        for column_name in definition.required_columns:
            if not _column_is_known(
                column_name,
                definition.required_tables,
                schema_map,
            ):
                issues.append(
                    MetadataIssue(
                        "warning",
                        f"{path}.required_columns",
                        f"required column {column_name!r} is not in the schema",
                    )
                )

    known_definitions = set(metadata.business_definitions)
    for rule in metadata.ambiguities.values():
        path = f"ambiguities.{rule.name}"
        for index, option in enumerate(rule.options):
            definition_key = normalize_term(option.definition)
            if definition_key not in known_definitions:
                issues.append(
                    MetadataIssue(
                        "warning",
                        f"{path}.options[{index}].definition",
                        f"option definition {option.definition!r} has no documented business definition",
                    )
                )

    return issues
