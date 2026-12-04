"""Safety checks and sandbox execution for model-generated SQL.

The model output is **untrusted**.  Before anything reaches SQLite, the SQL is
parsed with :mod:`sqlglot` (not just regex) and checked:

* exactly one statement;
* only ``SELECT`` / ``WITH … SELECT`` (set operations are allowed);
* no ``DROP`` / ``DELETE`` / ``UPDATE`` / ``INSERT`` / ``ALTER`` / ``CREATE`` /
  ``ATTACH`` / ``PRAGMA`` / … anywhere in the tree;
* no comment tricks or extra statements;
* every referenced table and column exists in the provided schema, with CTE
  and alias resolution; ``*`` / ``table.*`` are allowed;
* no table functions or dangerous SQLite functions (e.g. ``load_extension``).

Execution only happens on a fresh in-memory sandbox built by
:func:`data.fake_db.build_database`.  The connection is read-only
(``PRAGMA query_only``), has a ``sqlite3`` progress-handler timeout, and stops
after a row cap.  User questions and schemas are data, never instructions.
"""

from __future__ import annotations

import base64
import sqlite3
import time
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import sqlglot
from sqlglot import exp

UNANSWERABLE = "UNANSWERABLE"

_DEFAULT_TIMEOUT_SECONDS = 2.0
_DEFAULT_ROW_CAP = 100

_SELECT_ROOT_TYPES = (
    exp.Select,
    exp.Union,
    exp.Except,
    exp.Intersect,
)

_DANGEROUS_NODE_NAMES = (
    "Create",
    "Drop",
    "Insert",
    "Update",
    "Delete",
    "Alter",
    "AlterColumn",
    "Attach",
    "Detach",
    "Pragma",
    "Command",
    "Set",
    "Transaction",
    "Commit",
    "Rollback",
    "Vacuum",
    "Analyze",
    "Grant",
    "Revoke",
    "Copy",
    "Load",
    "Install",
    "Use",
    "Cache",
    "Uncache",
    "Export",
    "Import",
    "Into",
    "DropConstraint",
    "AddConstraint",
    "AlterTable",
)

_BLOCKED_FUNCTIONS = {
    "load_extension",
    "readfile",
    "writefile",
    "edit",
    "eval",
    "exec",
    "shell",
    "system",
    "pragma",
    "fts3_tokenizer",
}

_DANGEROUS_NODES = tuple(
    node_type
    for name in _DANGEROUS_NODE_NAMES
    if (node_type := getattr(exp, name, None)) is not None
)


class SchemaError(RuntimeError):
    """Raised when the provided schema cannot be parsed."""


class UnsafeSQLError(RuntimeError):
    """Raised when generated SQL is rejected by guardrails."""

    def __init__(self, verdict: GuardrailResult) -> None:
        super().__init__(verdict.reason)
        self.verdict = verdict


class SQLiteTimeoutError(RuntimeError):
    """Raised when sandbox execution exceeds the progress-handler timeout."""


class SQLiteExecutionError(RuntimeError):
    """Raised when safe SQL cannot execute on the sandbox database."""


@dataclass
class GuardrailResult:
    """Structured guardrail verdict."""

    ok: bool
    reason: str
    hallucinated_identifiers: list[str] = field(default_factory=list)
    sql: str = ""
    normalized_sql: str = ""
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable dictionary."""
        return {
            "ok": self.ok,
            "reason": self.reason,
            "hallucinated_identifiers": list(self.hallucinated_identifiers),
            "sql": self.sql,
            "normalized_sql": self.normalized_sql,
            "warnings": list(self.warnings),
        }


@dataclass
class ExecutionResult:
    """Result of executing safe SQL on the sandbox."""

    columns: list[str]
    rows: list[list[Any]]
    row_count: int
    truncated: bool
    timeout_seconds: float
    row_cap: int
    sql: str

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable dictionary."""
        return {
            "columns": list(self.columns),
            "rows": [list(row) for row in self.rows],
            "row_count": self.row_count,
            "truncated": self.truncated,
            "timeout_seconds": self.timeout_seconds,
            "row_cap": self.row_cap,
            "sql": self.sql,
        }


def _clean_identifier(name: Any) -> str:
    """Normalise identifiers (sqlglot expressions are unwrapped)."""
    if name is None:
        return ""
    if isinstance(name, exp.Expression):
        name = getattr(name, "name", None) or name.sql(dialect="sqlite")
    return str(name).strip().lower()


def _jsonable(value: Any) -> Any:
    """Convert SQLite values to JSON-friendly Python values."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, bytes):
        return base64.b64encode(value).decode("ascii")
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    return str(value)


@lru_cache(maxsize=128)
def _extract_schema(schema_sql: str) -> dict[str, dict[str, str]]:
    """Parse schema DDL into ``{table: {column: type}}`` (lowercase keys).

    The returned mapping is treated as read-only by all callers, so repeated
    retries against the same schema reuse one parse.
    """
    if not schema_sql or not schema_sql.strip():
        raise SchemaError("schema is empty")

    try:
        statements = sqlglot.parse(schema_sql, read="sqlite")
    except Exception as exc:
        raise SchemaError(f"could not parse schema: {exc}") from exc

    tables: dict[str, dict[str, str]] = {}

    for statement in statements:
        if statement is None or not isinstance(statement, exp.Create):
            continue
        if str(statement.args.get("kind") or "").upper() != "TABLE":
            continue

        schema_node = statement.this
        if not isinstance(schema_node, exp.Schema) or not isinstance(schema_node.this, exp.Table):
            continue

        table_name = _clean_identifier(schema_node.this.name)
        if not table_name:
            continue

        columns = tables.setdefault(table_name, {})
        for item in schema_node.expressions:
            if not isinstance(item, exp.ColumnDef):
                continue
            column_name = _clean_identifier(item.name)
            if not column_name:
                continue
            kind = item.args.get("kind")
            type_name = kind.sql(dialect="sqlite") if isinstance(kind, exp.DataType) else "TEXT"
            columns[column_name] = type_name

    if not tables:
        raise SchemaError("no CREATE TABLE statement found in schema")
    return tables


def _extract_ctes(statement: exp.Expression) -> tuple[set[str], dict[str, set[str]]]:
    """Collect CTE names and their explicit output columns."""
    names: set[str] = set()
    output_columns: dict[str, set[str]] = {}

    for cte in statement.find_all(exp.CTE):
        alias_node = cte.args.get("alias")
        name = _clean_identifier(
            getattr(alias_node, "this", None) or getattr(alias_node, "name", None) or cte.name
        )
        if not name:
            continue
        names.add(name)

        alias_columns = list(getattr(alias_node, "columns", None) or [])
        columns = {
            _clean_identifier(item)
            for item in (alias_columns + list(cte.expressions or []))
            if _clean_identifier(item)
        }
        if columns:
            output_columns[name] = columns

    return names, output_columns


def _extract_derived_tables(
    statement: exp.Expression,
) -> tuple[set[str], dict[str, set[str]]]:
    """Collect aliases and output columns of ``FROM (SELECT ...) AS alias``.

    A derived table is not a real schema table, but its alias is a valid
    qualifier in the outer query. Without this, correct queries such as
    ``SELECT sub.name FROM (SELECT name FROM users) AS sub`` are rejected as
    hallucinated identifiers. When the subquery projects ``*`` its exact output
    columns are unknown, so we allow any outer column and rely on the inner
    query's own schema validation plus SQLite execution.
    """
    names: set[str] = set()
    output_columns: dict[str, set[str]] = {}

    for subquery in statement.find_all(exp.Subquery):
        # Only table-like subqueries in FROM/JOIN are valid qualifiers; scalar
        # subqueries in the SELECT list are not.
        if not isinstance(subquery.parent, (exp.From, exp.Join)):
            continue
        alias = _clean_identifier(subquery.alias)
        if not alias:
            continue
        names.add(alias)

        named = {
            _clean_identifier(name)
            for name in (getattr(subquery.this, "named_selects", None) or [])
            if _clean_identifier(name)
        }
        if "*" in named:
            continue
        if named:
            output_columns[alias] = named

    return names, output_columns


def _extract_aliases(statement: exp.Expression) -> dict[str, str]:
    """Map table alias -> real table name."""
    aliases: dict[str, str] = {}
    for table in statement.find_all(exp.Table):
        alias = _clean_identifier(table.alias)
        name = _clean_identifier(table.name)
        if alias and name and alias != name:
            aliases[alias] = name
    return aliases


def _extract_output_aliases(statement: exp.Expression) -> set[str]:
    """Collect SELECT/ORDER output aliases that are not schema columns."""
    aliases: set[str] = set()
    for alias in statement.find_all(exp.Alias):
        name = _clean_identifier(alias.alias or alias.name or alias.output_name)
        if name:
            aliases.add(name)
    return aliases


def _blocked_function_name(func: exp.Func) -> str | None:
    name = _clean_identifier(func.name)
    return name if name in _BLOCKED_FUNCTIONS else None


def _collect_unknown_identifiers(
    statement: exp.Expression,
    schema_map: dict[str, dict[str, str]],
    cte_names: set[str],
    cte_columns: dict[str, set[str]],
    alias_map: dict[str, str],
    output_aliases: set[str],
) -> list[str]:
    """Return sorted unknown table/column identifiers."""
    unknown: set[str] = set()
    known_tables = set(schema_map) | set(cte_names) | {"main", "temp"}
    known_columns: dict[str, set[str]] = {
        table: set(columns) for table, columns in schema_map.items()
    }
    for table, columns in cte_columns.items():
        known_columns.setdefault(table, set()).update(columns)

    def add_unknown(value: str) -> None:
        if value:
            unknown.add(value)

    for table in statement.find_all(exp.Table):
        # Reject table functions like read_csv(...) / UNNEST(...).
        if not isinstance(table.this, exp.Identifier) and not isinstance(table.this, exp.Table):
            add_unknown(table.sql(dialect="sqlite"))
            continue

        name = _clean_identifier(table.name)
        if not name:
            add_unknown(table.sql(dialect="sqlite"))
            continue

        if name in known_tables or name in alias_map:
            continue
        # `schema.table` in SQLite; validate the final table name only.
        if name in schema_map or name in cte_names:
            continue
        add_unknown(name)

    for column in statement.find_all(exp.Column):
        name = _clean_identifier(column.name)
        table_name = _clean_identifier(column.table)

        if name == "*":
            if table_name and table_name not in known_tables and table_name not in alias_map:
                add_unknown(table_name)
            continue

        if not table_name and name in output_aliases:
            continue
        if not table_name and any(name in columns for columns in known_columns.values()):
            continue
        if not table_name and name in cte_names:
            continue

        resolved_table = alias_map.get(table_name, table_name)

        if not table_name:
            # Unqualified column: it must exist in at least one known table.
            if any(name in columns for columns in known_columns.values()):
                continue
            add_unknown(name)
            continue

        if resolved_table in cte_names:
            if name in known_columns.get(resolved_table, set()):
                continue
            if not known_columns.get(resolved_table):
                continue
            add_unknown(f"{resolved_table}.{name}")
            continue

        real_table = resolved_table
        if real_table not in schema_map:
            add_unknown(f"{table_name}.{name}")
            continue

        if name not in schema_map[real_table] and name != "*":
            add_unknown(f"{real_table}.{name}")

    return sorted(unknown)


def _known_identifier_names(
    schema_map: dict[str, dict[str, str]],
    cte_names: set[str],
    cte_columns: dict[str, set[str]],
    alias_map: dict[str, str],
    output_aliases: set[str],
) -> set[str]:
    """Every name that may legally be used as an identifier."""
    names: set[str] = set(alias_map) | set(alias_map.values())
    names |= set(cte_names) | set(output_aliases)
    for table, columns in schema_map.items():
        names.add(table)
        names.update(columns)
    for table, columns in cte_columns.items():
        names.add(table)
        names.update(columns)
    return names


def _literalize_quoted_columns(statement: exp.Expression, known_names: set[str]) -> None:
    """Turn ``"text"`` used as a value into a real string literal.

    SQLite accepts double quotes for string literals when the name is not a
    column (a legacy misfeature), but sqlglot parses ``"2003"`` as an
    identifier, so a correct ``WHERE year = "2003"`` would be reported as a
    hallucinated column and refused.  The public dataset and the fine-tuned
    model both emit that form.  Quoted names that *do* match a table/column/
    alias/CTE stay identifiers, and qualified names (``t."col"``) are never
    rewritten.
    """
    for column in list(statement.find_all(exp.Column)):
        ident = column.this
        if not isinstance(ident, exp.Identifier):
            continue
        if not ident.args.get("quoted") or column.table:
            continue
        if ident.name.lower() in known_names:
            continue
        column.replace(exp.Literal.string(ident.name))


def _emit_normalized(statement: exp.Expression) -> str:
    """Quote identifiers and apply SQLite's LIMIT-before-OFFSET rule."""
    for identifier in statement.find_all(exp.Identifier):
        identifier.set("quoted", True)
    if statement.args.get("offset") is not None and statement.args.get("limit") is None:
        statement.set("limit", exp.Limit(expression=exp.Literal.number(-1)))
    return statement.sql(dialect="sqlite")


def check_sql(sql: str, schema_sql: str) -> GuardrailResult:
    """Validate one SQLite SELECT query against a schema.

    Args:
        sql: Candidate SQL (model output). Never executed here.
        schema_sql: One or more ``CREATE TABLE`` statements.

    Returns:
        :class:`GuardrailResult`. ``ok=False`` for empty input,
        ``UNANSWERABLE``, multiple statements, non-SELECT roots, dangerous
        nodes, blocked functions, invalid SQL, or unknown identifiers.
    """
    sql_text = sql or ""
    if not sql_text.strip():
        return GuardrailResult(False, "empty SQL", [], sql=sql_text)

    if sql_text.strip().upper() == UNANSWERABLE:
        return GuardrailResult(False, "UNANSWERABLE", [], sql=sql_text)

    try:
        schema_map = _extract_schema(schema_sql)
    except SchemaError as exc:
        return GuardrailResult(False, f"schema error: {exc}", [], sql=sql_text)

    try:
        statements = [
            stmt
            for stmt in sqlglot.parse(sql_text, read="sqlite")
            if stmt is not None and not isinstance(stmt, exp.Semicolon)
        ]
    except Exception as exc:
        return GuardrailResult(False, f"SQL parse error: {exc}", [], sql=sql_text)

    if len(statements) != 1:
        return GuardrailResult(
            False,
            f"expected exactly one statement, got {len(statements)}",
            [],
            sql=sql_text,
        )

    statement = statements[0]

    if isinstance(statement, exp.Command):
        return GuardrailResult(
            False, f"unsupported statement: {statement.sql(dialect='sqlite')}", [], sql=sql_text
        )

    if not isinstance(statement, _SELECT_ROOT_TYPES):
        return GuardrailResult(
            False,
            f"only SELECT / WITH...SELECT is allowed, got {type(statement).__name__}",
            [],
            sql=sql_text,
        )

    dangerous = [node for node in statement.walk() if isinstance(node, _DANGEROUS_NODES)]
    if dangerous:
        kinds = sorted({type(node).__name__ for node in dangerous})
        return GuardrailResult(
            False,
            f"dangerous operation blocked: {', '.join(kinds)}",
            [],
            sql=sql_text,
        )

    for func in statement.find_all(exp.Func):
        blocked = _blocked_function_name(func)
        if blocked:
            return GuardrailResult(False, f"blocked function: {blocked}", [], sql=sql_text)

    cte_names, cte_columns = _extract_ctes(statement)
    derived_names, derived_columns = _extract_derived_tables(statement)
    cte_names.update(derived_names)
    for name, columns in derived_columns.items():
        cte_columns.setdefault(name, set()).update(columns)

    alias_map = _extract_aliases(statement)
    output_aliases = _extract_output_aliases(statement)

    _literalize_quoted_columns(
        statement,
        _known_identifier_names(schema_map, cte_names, cte_columns, alias_map, output_aliases),
    )

    hallucinated = _collect_unknown_identifiers(
        statement,
        schema_map,
        cte_names,
        cte_columns,
        alias_map,
        output_aliases,
    )

    normalized = _emit_normalized(statement)

    if hallucinated:
        return GuardrailResult(
            False,
            "unknown tables/columns not in schema",
            hallucinated,
            sql=sql_text,
            normalized_sql=normalized,
        )

    return GuardrailResult(
        True,
        "OK",
        [],
        sql=sql_text,
        normalized_sql=normalized,
    )


def _build_sandbox(
    schema_sql: str,
    rows_per_table: int,
    seed: int,
    hint_sql: str | None = None,
) -> sqlite3.Connection:
    """Build a fresh in-memory synthetic SQLite database."""
    try:
        from data.fake_db import build_database
    except ImportError as exc:  # pragma: no cover - repo layout
        raise SchemaError(f"could not import data.fake_db: {exc}") from exc

    try:
        connection = build_database(
            schema_sql,
            rows_per_table=rows_per_table,
            seed=seed,
            hint_sql=hint_sql,
        )
    except Exception as exc:
        raise SchemaError(f"could not build sandbox database: {exc}") from exc
    return connection


def _normalized_for_execution(sql: str) -> str:
    try:
        from data.fake_db import normalize_sqlite_sql

        return normalize_sqlite_sql(sql)
    except Exception:
        return sql


def execute_readonly(
    sql: str,
    schema_sql: str,
    *,
    timeout_seconds: float = _DEFAULT_TIMEOUT_SECONDS,
    row_cap: int = _DEFAULT_ROW_CAP,
    rows_per_table: int = 6,
    seed: int = 42,
    hint_sql: str | None = None,
) -> ExecutionResult:
    """Validate and execute SQL on a read-only in-memory sandbox.

    Raises:
        UnsafeSQLError: If :func:`check_sql` rejects the query.
        SQLiteTimeoutError: If the progress handler exceeds ``timeout_seconds``.
        SQLiteExecutionError: If SQLite rejects an otherwise safe query.
    """
    verdict = check_sql(sql, schema_sql)
    if not verdict.ok:
        raise UnsafeSQLError(verdict)

    if row_cap < 1:
        raise ValueError("row_cap must be >= 1")
    if timeout_seconds < 0:
        raise ValueError("timeout_seconds must be >= 0")

    connection = _build_sandbox(
        schema_sql, rows_per_table=rows_per_table, seed=seed, hint_sql=hint_sql
    )
    try:
        connection.execute("PRAGMA query_only = ON")
        # `PRAGMA query_only` is set after synthetic rows are inserted.
        executable_sql = verdict.normalized_sql or _normalized_for_execution(sql)
        started = time.monotonic()

        def progress_handler() -> int:
            if (time.monotonic() - started) > timeout_seconds:
                return 1
            return 0

        connection.set_progress_handler(progress_handler, 1000)
        cursor = connection.execute(executable_sql)
        try:
            fetched = cursor.fetchmany(row_cap + 1)
            columns = [description[0] for description in cursor.description or []]
        finally:
            cursor.close()
        connection.set_progress_handler(None, 0)

        truncated = len(fetched) > row_cap
        rows = [[_jsonable(value) for value in row] for row in fetched[:row_cap]]

        return ExecutionResult(
            columns=columns,
            rows=rows,
            row_count=len(rows),
            truncated=truncated,
            timeout_seconds=timeout_seconds,
            row_cap=row_cap,
            sql=executable_sql,
        )
    except sqlite3.OperationalError as exc:
        message = str(exc).lower()
        if "interrupted" in message:
            raise SQLiteTimeoutError(f"query exceeded {timeout_seconds}s sandbox timeout") from exc
        raise SQLiteExecutionError(f"SQLite execution error: {exc}") from exc
    except sqlite3.Error as exc:
        raise SQLiteExecutionError(f"SQLite execution error: {exc}") from exc
    finally:
        try:
            connection.set_progress_handler(None, 0)
        except sqlite3.Error:
            pass
        connection.close()
