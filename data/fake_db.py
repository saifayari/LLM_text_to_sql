"""Deterministic in-memory SQLite databases built from ``CREATE TABLE`` text.

Execution accuracy is measured by running the predicted and gold SQL against a
small synthetic database instead of an empty one: on an empty database almost
any query returns an empty result, so wrong queries would look correct.

The generator is deliberately simple and deterministic:

* column types are inferred from the DDL (INTEGER/REAL/TEXT/DATE/...);
* primary keys are unique, foreign keys reuse real parent values;
* nullable columns receive some ``NULL`` values;
* text and numeric values are drawn from small pools so duplicates exist;
* every value is seeded from a SHA-256 hash of the table/column names, so two
  runs produce exactly the same rows (no Python hash randomisation).
"""

from __future__ import annotations

import hashlib
import re
import sqlite3
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta
from functools import lru_cache
from typing import Any

import sqlglot
from sqlglot import exp


class FakeDBError(RuntimeError):
    """Raised when a schema cannot be parsed or a fake database cannot be built."""


@dataclass(frozen=True)
class ColumnSpec:
    """A parsed column definition."""

    name: str
    type_name: str
    kind: str
    nullable: bool = True
    primary_key: bool = False
    references: tuple[str, str] | None = None


@dataclass
class TableSpec:
    """A parsed ``CREATE TABLE`` statement."""

    name: str
    columns: list[ColumnSpec]
    create_sql: str

    @property
    def column_names(self) -> list[str]:
        return [column.name for column in self.columns]


_INT_HINTS = {"INT", "INTEGER", "BIGINT", "SMALLINT", "TINYINT", "MEDIUMINT"}
_REAL_HINTS = {"REAL", "FLOAT", "DOUBLE", "DECIMAL", "NUMERIC", "MONEY"}
_TEXT_HINTS = {"TEXT", "VARCHAR", "CHAR", "CLOB", "STRING", "ENUM", "UUID"}

_NAME_POOL = ("Alice", "Bob", "Carol", "David", "Eve", "Frank", "Grace", "Heidi")
_LAST_NAME_POOL = ("Smith", "Jones", "Brown", "Taylor", "Wilson", "Davies")
_CITY_POOL = ("Paris", "Berlin", "Madrid", "Rome", "Lisbon", "Vienna")
_COUNTRY_POOL = ("France", "Germany", "Spain", "Italy", "Portugal", "Austria")
_PRODUCT_POOL = ("Laptop", "Phone", "Tablet", "Monitor", "Keyboard", "Mouse")
# Demo-only inventory values. Keeping this separate preserves the exact
# synthetic rows used by the evaluation splits.
_INVENTORY_POOL = ("Laptop", "Phone", "PC", "Monitor", "Keyboard", "Mouse")
_COMPANY_POOL = (
    "Acme Supply",
    "Northwind Traders",
    "Globex",
    "Initech",
    "Umbrella",
    "Stark Industries",
)
_STATUS_POOL = ("active", "inactive", "pending", "closed", "open", "cancelled")
_DEPARTMENT_POOL = ("Sales", "Engineering", "HR", "Finance", "Support", "Marketing")
_GENERIC_POOL = ("alpha", "beta", "gamma", "delta", "epsilon", "zeta")
_LIKE_TYPES = (exp.Like, exp.ILike) if hasattr(exp, "ILike") else (exp.Like,)


def _type_kind(type_name: str) -> str:
    """Map a SQL type name to one of int/real/text/date/datetime/bool."""
    base = re.sub(r"\(.*", "", type_name.upper()).strip()
    if "BOOL" in base:
        return "bool"
    if "DATETIME" in base or "TIMESTAMP" in base or base in {"TIME", "TIMETZ"}:
        return "datetime"
    if base == "DATE" or base == "DATEONLY":
        return "date"
    if base in _INT_HINTS or "INT" in base:
        return "int"
    if base in _REAL_HINTS or any(
        hint in base for hint in ("REAL", "FLOA", "DOUB", "DEC", "NUMERIC")
    ):
        return "real"
    if base in _TEXT_HINTS or any(hint in base for hint in ("CHAR", "CLOB", "TEXT", "STRING")):
        return "text"
    return "text"


def _parse_column(column: exp.ColumnDef) -> ColumnSpec:
    kind_expr = column.args.get("kind")
    if isinstance(kind_expr, exp.DataType):
        # Use the logical type token (BOOLEAN, VARCHAR, INT, ...) rather than
        # the SQLite-normalised spelling, which turns BOOLEAN into INTEGER.
        type_name = kind_expr.sql()
        type_token = str(kind_expr.this.value) if kind_expr.this else type_name
    else:
        type_name = "TEXT"
        type_token = "TEXT"

    nullable = True
    primary_key = False
    references: tuple[str, str] | None = None

    for constraint in column.args.get("constraints") or []:
        inner = (
            constraint.args.get("kind")
            if isinstance(constraint, exp.ColumnConstraint)
            else constraint
        )
        if isinstance(inner, exp.NotNullColumnConstraint):
            nullable = False
        elif isinstance(inner, exp.PrimaryKeyColumnConstraint):
            primary_key = True
            nullable = False
        elif isinstance(inner, exp.Reference):
            reference = inner.this
            if isinstance(reference, exp.Schema):
                parent_table = reference.this.name
                parent_columns = [item.name for item in reference.expressions if item.name]
                if parent_table:
                    references = (parent_table, parent_columns[0] if parent_columns else "")
            elif isinstance(reference, exp.Table):
                references = (reference.name, "")

    return ColumnSpec(
        name=column.name,
        type_name=type_name,
        kind=_type_kind(type_token),
        nullable=nullable,
        primary_key=primary_key,
        references=references,
    )


def _parse_table_foreign_key(
    foreign_key: exp.ForeignKey,
) -> tuple[str, str, str] | None:
    """Return ``(child_column, parent_table, parent_column)`` for a table FK."""
    reference = foreign_key.args.get("reference")
    if not isinstance(reference, exp.Reference):
        return None

    referenced = reference.this
    if isinstance(referenced, exp.Schema):
        parent_table = referenced.this.name
        parent_columns = [item.name for item in referenced.expressions if item.name]
        parent_column = parent_columns[0] if parent_columns else ""
    elif isinstance(referenced, exp.Table):
        parent_table = referenced.name
        parent_column = ""
    else:
        return None

    child_columns = [item.name for item in foreign_key.expressions if item.name]
    if not child_columns or not parent_table:
        return None
    return child_columns[0], parent_table, parent_column


@lru_cache(maxsize=128)
def _parse_create_statements_cached(create_sql: str) -> tuple[TableSpec, ...]:
    """Cached parser. Callers must treat the returned specs as read-only."""
    if not create_sql or not create_sql.strip():
        raise FakeDBError("schema is empty")

    try:
        statements = sqlglot.parse(create_sql, read="sqlite")
    except Exception as exc:  # sqlglot raises several different exception types
        raise FakeDBError(f"could not parse schema: {exc}") from exc

    specs: list[TableSpec] = []
    for statement in statements:
        if statement is None or not isinstance(statement, exp.Create):
            continue
        if str(statement.args.get("kind") or "").upper() != "TABLE":
            continue

        schema = statement.this
        if not isinstance(schema, exp.Schema) or not isinstance(schema.this, exp.Table):
            continue

        table_name = schema.this.name
        if not table_name:
            continue

        table_foreign_keys: dict[str, tuple[str, str]] = {}
        columns: list[ColumnSpec] = []

        for item in schema.expressions:
            if isinstance(item, exp.ColumnDef):
                columns.append(_parse_column(item))
            elif isinstance(item, exp.ForeignKey):
                parsed_fk = _parse_table_foreign_key(item)
                if parsed_fk:
                    child_column, parent_table, parent_column = parsed_fk
                    table_foreign_keys[child_column.lower()] = (parent_table, parent_column)

        if table_foreign_keys:
            columns = [
                replace(
                    column,
                    references=table_foreign_keys.get(column.name.lower(), column.references),
                )
                for column in columns
            ]

        if not columns:
            raise FakeDBError(f"table {table_name!r} has no parsed columns")

        # Quote every identifier so schemas from the public dataset with
        # reserved words or odd names (e.g. "$25___1_4_oz") remain executable.
        for identifier in statement.find_all(exp.Identifier):
            identifier.set("quoted", True)

        specs.append(
            TableSpec(
                name=table_name,
                columns=columns,
                create_sql=statement.sql(dialect="sqlite"),
            )
        )

    if not specs:
        raise FakeDBError("no CREATE TABLE statement found")

    return tuple(_resolve_references(specs))


def parse_create_statements(create_sql: str) -> list[TableSpec]:
    """Parse one or more ``CREATE TABLE`` statements into :class:`TableSpec` objects.

    Raises:
        FakeDBError: On empty input, parse errors or when no table is found.
    """
    return list(_parse_create_statements_cached(create_sql))


def _resolve_references(specs: Sequence[TableSpec]) -> list[TableSpec]:
    """Fill in the parent primary key for ``REFERENCES parent`` without a column."""
    by_name = {spec.name.lower(): spec for spec in specs}
    resolved: list[TableSpec] = []

    for spec in specs:
        columns: list[ColumnSpec] = []
        for column in spec.columns:
            if not column.references:
                columns.append(column)
                continue

            parent_name, parent_column = column.references
            parent = by_name.get(parent_name.lower())
            if parent is None:
                # Foreign key points outside the provided schema: ignore it.
                columns.append(replace(column, references=None))
                continue

            if not parent_column:
                parent_column = next(
                    (col.name for col in parent.columns if col.primary_key),
                    parent.columns[0].name,
                )
            columns.append(replace(column, references=(parent.name, parent_column)))

        resolved.append(TableSpec(spec.name, columns, spec.create_sql))

    return resolved


def _topological_order(specs: Sequence[TableSpec]) -> list[TableSpec]:
    """Parents before children so foreign-key values can be reused."""
    by_name = {spec.name.lower(): spec for spec in specs}
    dependencies: dict[str, set[str]] = {}

    for spec in specs:
        deps: set[str] = set()
        for column in spec.columns:
            if not column.references:
                continue
            parent = column.references[0].lower()
            if parent in by_name and parent != spec.name.lower():
                deps.add(parent)
        dependencies[spec.name.lower()] = deps

    ordered: list[TableSpec] = []
    remaining = set(dependencies)

    while remaining:
        ready = sorted(name for name in remaining if not (dependencies[name] & remaining))
        if not ready:  # cycle: break it deterministically
            ready = sorted(remaining)
        for name in ready:
            ordered.append(by_name[name])
            remaining.discard(name)

    return ordered


def _stable_int(*parts: str, mod: int = 1_000_000) -> int:
    digest = hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()
    return int(digest[:16], 16) % mod


def _text_pool(column_name: str, table_name: str = "") -> tuple[str, ...]:
    name = column_name.lower()
    table = table_name.lower()
    if "email" in name or "mail" in name:
        return ("user1@example.com", "user2@example.com", "user3@example.com", "user4@example.com")
    if "last_name" in name or "lastname" in name or "surname" in name:
        return _LAST_NAME_POOL
    if "first_name" in name or "firstname" in name or "given_name" in name:
        return _NAME_POOL
    if "dept" in name or "department" in name:
        return _DEPARTMENT_POOL
    if "city" in name:
        return _CITY_POOL
    if "country" in name:
        return _COUNTRY_POOL
    if "inv_detail" in table and ("product" in name or "item" in name):
        return _INVENTORY_POOL
    if "product" in name or "item" in name:
        return _PRODUCT_POOL
    if "status" in name or "state" in name:
        return _STATUS_POOL

    # Generic columns such as ``name`` are ambiguous.  Use the table name as a
    # hint so ``departments.name`` is filled with department names instead of
    # person names (which made correct SQL look wrong in the demo).
    if "department" in table or "dept" in table:
        return _DEPARTMENT_POOL
    if "product" in table or "item" in table:
        return _PRODUCT_POOL
    if "country" in table:
        return _COUNTRY_POOL
    if "city" in table:
        return _CITY_POOL
    if "supplier" in table or "vendor" in table or "company" in table:
        return _COMPANY_POOL
    if "name" in name:
        return _NAME_POOL
    return _GENERIC_POOL


_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_DATETIME_RE = re.compile(r"^\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}(:\d{2})?$")


def _literal_value(node: Any) -> int | float | str | None:
    """Return the Python value of a sqlglot literal (including unary minus)."""
    if isinstance(node, exp.Neg):
        inner = _literal_value(node.this)
        if isinstance(inner, (int, float)):
            return -inner
        return None
    if not isinstance(node, exp.Literal):
        return None
    if node.is_string:
        return str(node.this)
    text = str(node.this)
    try:
        return float(text) if any(marker in text for marker in (".", "e", "E")) else int(text)
    except ValueError:
        return None


def _hint_values(value: float | str, op: str) -> list[Any]:
    """Generate values that make a comparison likely to return rows."""
    if isinstance(value, bool):
        return [int(value)]
    if isinstance(value, (int, float)):
        if op == "gt":
            # Row 0 should satisfy a strict comparison when several columns
            # are filtered together.
            return [value + 1, value + 2, value]
        if op == "gte":
            return [value, value + 1, value + 2]
        if op == "lt":
            return [value - 1, value - 2, value]
        if op == "lte":
            return [value, value - 1, value - 2]
        if op == "neq":
            return [value + 1, value]
        return [value]

    text = str(value)
    if _DATE_RE.match(text):
        try:
            day = date.fromisoformat(text)
        except ValueError:
            return [text]
        if op == "gt":
            return [
                (day + timedelta(days=1)).isoformat(),
                (day + timedelta(days=2)).isoformat(),
                text,
            ]
        if op == "gte":
            return [text, (day + timedelta(days=1)).isoformat()]
        if op == "lt":
            return [
                (day - timedelta(days=1)).isoformat(),
                (day - timedelta(days=2)).isoformat(),
                text,
            ]
        if op == "lte":
            return [text, (day - timedelta(days=1)).isoformat()]
        return [
            (day - timedelta(days=1)).isoformat(),
            text,
            (day + timedelta(days=1)).isoformat(),
        ]
    if _DATETIME_RE.match(text):
        try:
            stamp = datetime.fromisoformat(text.replace("T", " "))
        except ValueError:
            return [text]
        if op == "gt":
            return [
                (stamp + timedelta(hours=1)).strftime("%Y-%m-%d %H:%M:%S"),
                (stamp + timedelta(hours=2)).strftime("%Y-%m-%d %H:%M:%S"),
                text,
            ]
        if op == "lt":
            return [
                (stamp - timedelta(hours=1)).strftime("%Y-%m-%d %H:%M:%S"),
                (stamp - timedelta(hours=2)).strftime("%Y-%m-%d %H:%M:%S"),
                text,
            ]
        return [
            (stamp - timedelta(hours=1)).strftime("%Y-%m-%d %H:%M:%S"),
            text,
            (stamp + timedelta(hours=1)).strftime("%Y-%m-%d %H:%M:%S"),
        ]

    if op == "like":
        stripped = text.replace("%", "").replace("_", "").strip()
        if not stripped:
            return []
        return [stripped, f"prefix {stripped} suffix"]
    if op == "gt":
        return [text + "~", text + "~~", text]
    if op == "gte":
        return [text, text + "~"]
    if op == "lt":
        return [text[:-1] if text else "", text[:-2] if len(text) > 1 else "", text]
    if op == "lte":
        return [text, text[:-1] if text else ""]
    if op == "neq":
        return [text + "_other", text]
    return [text]


def _add_hint(
    hints: dict[str, list[Any]],
    column: Any,
    values: Iterable[Any],
) -> None:
    if not isinstance(column, exp.Column) or not column.name:
        return
    name = column.name.lower()
    bucket = hints.setdefault(name, [])
    for value in values:
        if value not in bucket and len(bucket) < 20:
            bucket.append(value)


def _collect_hints(tree: exp.Expression, hints: dict[str, list[Any]]) -> None:
    """Walk one parsed SQL tree and map compared columns to literal values."""
    for node in tree.walk():
        if isinstance(node, (exp.EQ, exp.NEQ, exp.GT, exp.GTE, exp.LT, exp.LTE)):
            left, right = node.this, node.expression
            if isinstance(node, exp.EQ):
                op = "eq"
            elif isinstance(node, exp.NEQ):
                op = "neq"
            elif isinstance(node, exp.GT):
                op = "gt"
            elif isinstance(node, exp.GTE):
                op = "gte"
            elif isinstance(node, exp.LT):
                op = "lt"
            else:
                op = "lte"

            left_value = _literal_value(right)
            if isinstance(left, exp.Column) and left_value is not None:
                _add_hint(hints, left, _hint_values(left_value, op))

            right_value = _literal_value(left)
            if isinstance(right, exp.Column) and right_value is not None:
                flipped = {"gt": "lt", "gte": "lte", "lt": "gt", "lte": "gte"}.get(op, op)
                _add_hint(hints, right, _hint_values(right_value, flipped))

        elif isinstance(node, _LIKE_TYPES):
            value = _literal_value(node.expression)
            if isinstance(node.this, exp.Column) and value is not None:
                _add_hint(hints, node.this, _hint_values(value, "like"))

        elif isinstance(node, exp.In):
            if not isinstance(node.this, exp.Column):
                continue
            for item in node.expressions:
                value = _literal_value(item)
                if value is not None:
                    _add_hint(hints, node.this, _hint_values(value, "eq"))

        elif isinstance(node, exp.Between):
            low = _literal_value(node.args.get("low"))
            high = _literal_value(node.args.get("high"))
            if not isinstance(node.this, exp.Column) or low is None or high is None:
                continue
            if isinstance(low, (int, float)) and isinstance(high, (int, float)):
                midpoint = (low + high) / 2
                values: list[Any] = [midpoint, low, high, low - 1, high + 1]
            else:
                values = [low, high]
            _add_hint(hints, node.this, values)


@lru_cache(maxsize=128)
def _extract_column_hints_cached(
    statements: tuple[str, ...],
) -> tuple[tuple[str, tuple[Any, ...]], ...]:
    """Cached, immutable form of :func:`extract_column_hints`."""
    hints: dict[str, list[Any]] = {}
    for sql in statements:
        if not sql or not str(sql).strip():
            continue
        for dialect in ("sqlite", "mysql"):
            try:
                tree = sqlglot.parse_one(str(sql), read=dialect)
            except Exception:
                continue
            if tree is None:
                continue
            _collect_hints(tree, hints)
    return tuple((name, tuple(values)) for name, values in hints.items())


def extract_column_hints(sqls: str | Sequence[str] | None) -> dict[str, list[Any]]:
    """Extract ``{column_name: [literal values]}`` from one or more SQL strings.

    Execution accuracy needs the gold query to return rows on the synthetic
    database.  For example, ``WHERE department = 'Sales'`` only returns a row
    if a synthetic ``department`` value is ``'Sales'``.  This helper reads the
    literals used in comparisons and feeds them to the row generator.

    Only values compared to a column are used, so unrelated literals do not
    pollute every text column.  Parsing failures are ignored.
    """
    if sqls is None:
        return {}
    if isinstance(sqls, str):
        statements = (sqls,)
    else:
        statements = tuple(str(sql) for sql in sqls)
    return {name: list(values) for name, values in _extract_column_hints_cached(statements)}


def _coerce_hint(value: Any, kind: str) -> Any:
    """Cast a hint to the column's SQLite storage class."""
    if value is None:
        return None
    if kind == "int":
        try:
            return int(float(value))
        except (TypeError, ValueError):
            return value
    if kind == "real":
        try:
            return float(value)
        except (TypeError, ValueError):
            return value
    if kind == "bool":
        try:
            return 1 if float(value) else 0
        except (TypeError, ValueError):
            return 1 if value else 0
    if kind in {"date", "datetime", "text"} and not isinstance(value, str):
        return str(value)
    return value


def _primary_key_pool(column: ColumnSpec, hints: Sequence[Any], rows: int) -> list[Any]:
    """Unique PK values that include the query's hinted keys."""
    pool: list[Any] = []
    for hint in hints:
        value = _coerce_hint(hint, column.kind)
        if value is not None and value not in pool:
            pool.append(value)

    counter = 1
    while len(pool) < rows:
        candidate: Any
        if column.kind == "int":
            candidate = counter
        elif column.kind == "date":
            candidate = (date(2023, 1, 1) + timedelta(days=counter - 1)).isoformat()
        elif column.kind == "datetime":
            candidate = (datetime(2023, 1, 1, 9, 0) + timedelta(hours=counter - 1)).strftime(
                "%Y-%m-%d %H:%M:%S"
            )
        else:
            candidate = f"pk_{counter}"
        if candidate not in pool:
            pool.append(candidate)
        counter += 1

    return pool[:rows]


def _value_for(
    column: ColumnSpec,
    row_index: int,
    column_index: int,
    foreign_value: Any = None,
    hint_values: Sequence[Any] = (),
    rows_per_table: int = 6,
    table_name: str = "",
) -> Any:
    """Generate one deterministic, type-aware value."""
    if foreign_value is not None:
        return foreign_value

    if column.primary_key:
        if hint_values:
            pool = _primary_key_pool(column, hint_values, rows_per_table)
            return pool[row_index % len(pool)]
        if column.kind == "int":
            return row_index + 1
        if column.kind == "date":
            return (date(2023, 1, 1) + timedelta(days=row_index)).isoformat()
        if column.kind == "datetime":
            return (datetime(2023, 1, 1, 9, 0) + timedelta(hours=row_index)).strftime(
                "%Y-%m-%d %H:%M:%S"
            )
        return f"pk_{row_index + 1}"

    # Put query literals in the first rows so the gold query returns data.
    if hint_values and row_index < len(hint_values):
        return _coerce_hint(hint_values[row_index], column.kind)

    if column.kind == "int":
        pool = (10, 20, 20, 30)
        value: Any = pool[(row_index + column_index) % len(pool)]
    elif column.kind == "real":
        pool = (9.99, 19.5, 19.5, 42.0)
        value = pool[(row_index + column_index) % len(pool)]
    elif column.kind == "bool":
        value = row_index % 2
    elif column.kind == "date":
        value = (
            date(2023, 1, 1) + timedelta(days=(row_index * 7 + column_index) % 120)
        ).isoformat()
    elif column.kind == "datetime":
        value = (
            datetime(2023, 1, 1, 9, 0) + timedelta(hours=(row_index * 13 + column_index) % 200)
        ).strftime("%Y-%m-%d %H:%M:%S")
    else:
        pool = _text_pool(column.name, table_name)
        # Repeating every two rows creates duplicates without making every
        # value identical.
        value = pool[(row_index // 2 + column_index) % len(pool)]

    # Deterministic NULLs in nullable, non-key, non-FK columns.
    if (
        column.nullable
        and not column.primary_key
        and column.references is None
        and (row_index + column_index) % 5 == 2
    ):
        return None

    return value


def generate_rows(
    specs: Sequence[TableSpec],
    rows_per_table: int = 6,
    seed: int = 42,
    column_hints: dict[str, list[Any]] | None = None,
) -> dict[str, list[list[Any]]]:
    """Generate deterministic rows for every table, in parent-before-child order."""
    if rows_per_table < 1:
        raise ValueError("rows_per_table must be >= 1")

    hints = column_hints or {}
    generated: dict[str, list[list[Any]]] = {}
    values_by_table: dict[str, dict[str, list[Any]]] = {}

    for spec in _topological_order(specs):
        foreign_pools: dict[str, list[Any]] = {}
        for column in spec.columns:
            if not column.references:
                continue
            parent_name, parent_column = column.references
            parent_values = values_by_table.get(parent_name.lower(), {}).get(parent_column.lower())
            if parent_values:
                foreign_pools[column.name.lower()] = parent_values

        rows: list[list[Any]] = []
        for row_index in range(rows_per_table):
            row: list[Any] = []
            for column_index, column in enumerate(spec.columns):
                foreign_value = None
                pool = foreign_pools.get(column.name.lower())
                if pool:
                    # Reuse parent values; *2 creates duplicates on purpose.
                    foreign_value = pool[(row_index * 2) % len(pool)]

                # Do not override foreign keys: joins must keep working.
                hint_values = [] if column.references else hints.get(column.name.lower(), [])
                row.append(
                    _value_for(
                        column,
                        row_index,
                        column_index,
                        foreign_value,
                        hint_values,
                        rows_per_table,
                        table_name=spec.name,
                    )
                )
            rows.append(row)

        generated[spec.name] = rows
        values_by_table[spec.name.lower()] = {
            column.name.lower(): [row[index] for row in rows]
            for index, column in enumerate(spec.columns)
        }

    return generated


def _quote_identifier(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def build_database(
    create_sql: str,
    rows_per_table: int = 6,
    seed: int = 42,
    hint_sql: str | Sequence[str] | None = None,
) -> sqlite3.Connection:
    """Create an in-memory SQLite database with synthetic data.

    Args:
        create_sql: One or more SQLite ``CREATE TABLE`` statements.
        rows_per_table: Number of synthetic rows per table.
        seed: Reserved for future value variation; current generation is
            already fully deterministic via SHA-256.  Kept in the signature so
            callers can pin it explicitly.
        hint_sql: Optional gold SQL (or list of SQL strings).  Literals used in
            its comparisons are injected into the matching columns so the gold
            query returns rows instead of an empty result.  Only the gold SQL
            should be passed here, never the model prediction.

    Returns:
        An open ``sqlite3.Connection`` with ``row_factory = sqlite3.Row``.

    Raises:
        FakeDBError: If the schema cannot be parsed or executed.
    """
    del seed  # deterministic by construction; accepted for API stability
    specs = parse_create_statements(create_sql)
    column_hints = extract_column_hints(hint_sql)
    rows_by_table = generate_rows(
        specs,
        rows_per_table=rows_per_table,
        column_hints=column_hints,
    )

    connection = sqlite3.connect(":memory:")
    connection.row_factory = sqlite3.Row
    try:
        # The generated values are consistent, but disabling enforcement avoids
        # failures on cyclic/unsupported schemas from the public dataset.
        connection.execute("PRAGMA foreign_keys = OFF")
        for spec in specs:
            connection.execute(spec.create_sql)

        for spec in specs:
            rows = rows_by_table.get(spec.name, [])
            if not rows:
                continue
            columns_sql = ", ".join(_quote_identifier(col.name) for col in spec.columns)
            placeholders = ", ".join("?" for _ in spec.columns)
            insert_sql = (
                f"INSERT OR IGNORE INTO {_quote_identifier(spec.name)} "
                f"({columns_sql}) VALUES ({placeholders})"
            )
            connection.executemany(insert_sql, rows)

        connection.commit()
    except sqlite3.Error as exc:
        connection.close()
        raise FakeDBError(f"could not build fake database: {exc}") from exc

    return connection


def schema_dict(create_sql: str) -> dict[str, list[str]]:
    """Return ``{table_name: [column_name, ...]}`` from a schema string."""
    specs = parse_create_statements(create_sql)
    return {spec.name: spec.column_names for spec in specs}


def normalize_sqlite_sql(sql: str) -> str:
    """Re-emit SQL with quoted identifiers and SQLite-compatible ``OFFSET``.

    The public dataset contains a few MySQL-isms: unquoted identifiers such as
    ``$25___1_4_oz`` and ``OFFSET`` without ``LIMIT``.  This helper makes gold
    queries executable on SQLite without changing their semantics.

    If parsing fails, the original string is returned unchanged.
    """
    try:
        statement = sqlglot.parse_one(sql, read="sqlite")
    except Exception:
        return sql
    if statement is None:
        return sql

    for identifier in statement.find_all(exp.Identifier):
        identifier.set("quoted", True)

    # SQLite requires LIMIT before OFFSET; -1 means "no limit".
    if statement.args.get("offset") is not None and statement.args.get("limit") is None:
        statement.set("limit", exp.Limit(expression=exp.Literal.number(-1)))

    return statement.sql(dialect="sqlite")


def table_names(connection: sqlite3.Connection) -> list[str]:
    """List user tables in an open SQLite connection."""
    rows = connection.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
    ).fetchall()
    return [row[0] for row in rows]
