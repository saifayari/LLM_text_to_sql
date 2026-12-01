"""Demo catalog and schema introspection for the Streamlit application.

The demo databases are **not** files on disk: they are built deterministically
in memory by :func:`data.fake_db.build_database`, using the same schema-driven
sandbox that the evaluator and the guardrails already use.  This keeps the app
on a single, hardened execution path.

Each example question carries a trusted ``hint_sql``.  Hints are fixtures
written by us (never model output) and are only used to seed realistic values
into the synthetic tables, exactly like the evaluation harness does.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from typing import Any

from data.fake_db import build_database, parse_create_statements

__all__ = [
    "DEMO_CASES",
    "ColumnInfo",
    "DemoCase",
    "ExampleQuestion",
    "SchemaInfo",
    "TableInfo",
    "get_demo_case",
    "inspect_schema",
]


@dataclass(frozen=True)
class ExampleQuestion:
    """One clickable demo question plus its trusted seed hint."""

    question: str
    hint_sql: str | None = None


@dataclass(frozen=True)
class DemoCase:
    """A self-contained demo database definition."""

    key: str
    label: str
    description: str
    schema: str
    examples: tuple[ExampleQuestion, ...]

    @property
    def example_questions(self) -> list[str]:
        return [example.question for example in self.examples]

    def hint_for(self, question: str) -> str | None:
        for example in self.examples:
            if example.question == question:
                return example.hint_sql
        return None


EMPLOYEES_SCHEMA = """CREATE TABLE departments (
    dept_id INTEGER PRIMARY KEY,
    dept_name TEXT NOT NULL
);
CREATE TABLE employees (
    emp_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    dept_id INTEGER REFERENCES departments(dept_id),
    salary REAL,
    hired_on DATE
);"""

ECOMMERCE_SCHEMA = """CREATE TABLE customers (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    email TEXT,
    city TEXT
);
CREATE TABLE products (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    category TEXT,
    price REAL
);
CREATE TABLE orders (
    id INTEGER PRIMARY KEY,
    customer_id INTEGER REFERENCES customers(id),
    product_id INTEGER REFERENCES products(id),
    quantity INTEGER,
    amount REAL,
    order_date TEXT,
    status TEXT
);"""

SCHOOL_SCHEMA = """CREATE TABLE students (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    age INTEGER,
    grade_level TEXT
);
CREATE TABLE courses (
    id INTEGER PRIMARY KEY,
    title TEXT NOT NULL,
    department TEXT
);
CREATE TABLE enrollments (
    id INTEGER PRIMARY KEY,
    student_id INTEGER REFERENCES students(id),
    course_id INTEGER REFERENCES courses(id),
    semester TEXT,
    score REAL
);"""


DEMO_CASES: tuple[DemoCase, ...] = (
    DemoCase(
        key="employees",
        label="Employees & departments",
        description=(
            "Two related tables: departments and their employees, with salary "
            "and hire date."
        ),
        schema=EMPLOYEES_SCHEMA,
        examples=(
            ExampleQuestion(
                "List the names of employees who work in the Sales department.",
                "SELECT name FROM employees WHERE dept_id = "
                "(SELECT dept_id FROM departments WHERE dept_name = 'Sales')",
            ),
            ExampleQuestion(
                "Which department has the highest average salary?",
                "SELECT d.dept_name FROM departments AS d "
                "JOIN employees AS e ON d.dept_id = e.dept_id "
                "GROUP BY d.dept_name ORDER BY AVG(e.salary) DESC LIMIT 1",
            ),
            ExampleQuestion(
                "Show each department with the number of employees.",
                "SELECT d.dept_name, COUNT(e.emp_id) FROM departments AS d "
                "JOIN employees AS e ON d.dept_id = e.dept_id GROUP BY d.dept_name",
            ),
        ),
    ),
    DemoCase(
        key="ecommerce",
        label="E-commerce orders",
        description="Customers, products and orders: a small three-table commerce model.",
        schema=ECOMMERCE_SCHEMA,
        examples=(
            ExampleQuestion(
                "Show the top 5 customers by total order amount.",
                "SELECT c.name, SUM(o.amount) AS total FROM customers AS c "
                "JOIN orders AS o ON c.id = o.customer_id "
                "GROUP BY c.id, c.name ORDER BY total DESC LIMIT 5",
            ),
            ExampleQuestion(
                "How many orders are in each status?",
                "SELECT status, COUNT(*) FROM orders GROUP BY status",
            ),
            ExampleQuestion(
                "List all products with their prices.",
                "SELECT name, price FROM products",
            ),
        ),
    ),
    DemoCase(
        key="school",
        label="School enrollment",
        description="Students, courses and enrollments, with grades and scores.",
        schema=SCHOOL_SCHEMA,
        examples=(
            ExampleQuestion(
                "Which courses have the most enrollments?",
                "SELECT c.title, COUNT(e.id) AS enrollments FROM courses AS c "
                "JOIN enrollments AS e ON c.id = e.course_id "
                "GROUP BY c.id, c.title ORDER BY enrollments DESC",
            ),
            ExampleQuestion(
                "List students enrolled in the Database course.",
                "SELECT s.name FROM students AS s "
                "JOIN enrollments AS e ON s.id = e.student_id "
                "JOIN courses AS c ON e.course_id = c.id WHERE c.title = 'Database'",
            ),
            ExampleQuestion(
                "Show the number of students in each grade level.",
                "SELECT grade_level, COUNT(*) FROM students GROUP BY grade_level",
            ),
        ),
    ),
)

_BY_KEY = {case.key: case for case in DEMO_CASES}


def get_demo_case(key: str) -> DemoCase:
    """Return a demo case by key.

    Raises:
        KeyError: If the key is unknown.
    """
    return _BY_KEY[key]


@dataclass(frozen=True)
class ColumnInfo:
    """One column in an inspected table."""

    name: str
    type_name: str
    nullable: bool
    primary_key: bool
    references: str | None = None


@dataclass(frozen=True)
class TableInfo:
    """One table with metadata and a small sample of its rows."""

    name: str
    columns: tuple[ColumnInfo, ...]
    row_count: int
    sample_columns: tuple[str, ...]
    sample_rows: tuple[tuple[Any, ...], ...]
    create_sql: str

    @property
    def column_count(self) -> int:
        return len(self.columns)


@dataclass(frozen=True)
class SchemaInfo:
    """Inspection result for a whole schema."""

    tables: tuple[TableInfo, ...]
    ddl: str

    @property
    def table_count(self) -> int:
        return len(self.tables)

    @property
    def column_count(self) -> int:
        return sum(table.column_count for table in self.tables)

    @property
    def row_count(self) -> int:
        return sum(table.row_count for table in self.tables)

    def table(self, name: str) -> TableInfo:
        for table in self.tables:
            if table.name.lower() == name.lower():
                return table
        raise KeyError(name)


def _quote_identifier(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _references(column: Any) -> str | None:
    reference = getattr(column, "references", None)
    if not reference:
        return None
    parent_table, parent_column = reference
    return f"{parent_table}.{parent_column}"


def _sample(
    connection: sqlite3.Connection,
    table_name: str,
    limit: int,
) -> tuple[tuple[str, ...], tuple[tuple[Any, ...], ...]]:
    cursor = connection.execute(
        f"SELECT * FROM {_quote_identifier(table_name)} LIMIT ?", (limit,)
    )
    try:
        columns = tuple(description[0] for description in cursor.description or ())
        rows = tuple(tuple(row) for row in cursor.fetchall())
    finally:
        cursor.close()
    return columns, rows


def _count(connection: sqlite3.Connection, table_name: str) -> int:
    row = connection.execute(
        f"SELECT COUNT(*) FROM {_quote_identifier(table_name)}"
    ).fetchone()
    return int(row[0]) if row else 0


def inspect_schema(
    schema_sql: str,
    *,
    hint_sql: str | None = None,
    rows_per_table: int = 6,
    sample_limit: int = 5,
    seed: int = 42,
) -> SchemaInfo:
    """Build the in-memory demo database and describe every table.

    Args:
        schema_sql: One or more SQLite ``CREATE TABLE`` statements.
        hint_sql: Optional trusted SQL used only to seed realistic values.
        rows_per_table: Synthetic rows generated per table.
        sample_limit: Maximum sample rows returned per table.
        seed: Deterministic sandbox seed.

    Returns:
        :class:`SchemaInfo` with columns, row counts and sample rows.

    Raises:
        FakeDBError: If the schema cannot be parsed or the sandbox fails.
        ValueError: If ``sample_limit`` is negative.
    """
    if sample_limit < 0:
        raise ValueError("sample_limit must be >= 0")

    specs = parse_create_statements(schema_sql)
    connection = build_database(
        schema_sql,
        rows_per_table=rows_per_table,
        seed=seed,
        hint_sql=hint_sql,
    )
    try:
        tables: list[TableInfo] = []
        for spec in specs:
            columns = tuple(
                ColumnInfo(
                    name=column.name,
                    type_name=column.type_name,
                    nullable=column.nullable,
                    primary_key=column.primary_key,
                    references=_references(column),
                )
                for column in spec.columns
            )
            sample_columns, sample_rows = (
                _sample(connection, spec.name, sample_limit)
                if sample_limit
                else ((), ())
            )
            tables.append(
                TableInfo(
                    name=spec.name,
                    columns=columns,
                    row_count=_count(connection, spec.name),
                    sample_columns=sample_columns,
                    sample_rows=sample_rows,
                    create_sql=spec.create_sql,
                )
            )
    finally:
        connection.close()

    return SchemaInfo(tables=tuple(tables), ddl=schema_sql.strip())
