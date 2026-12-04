"""Tests for the deterministic synthetic SQLite database builder."""

from __future__ import annotations

import sqlite3

import pytest

from data.fake_db import (
    FakeDBError,
    build_database,
    extract_column_hints,
    parse_create_statements,
    schema_dict,
    table_names,
)

SCHEMA = """
CREATE TABLE departments (
    dept_id INTEGER PRIMARY KEY,
    dept_name TEXT NOT NULL
);

CREATE TABLE employees (
    emp_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    dept_id INTEGER REFERENCES departments(dept_id),
    salary REAL,
    hired_on DATE,
    active BOOLEAN
);
"""

INVENTORY_SCHEMA = """
CREATE TABLE inv_detail (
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
);
"""


def _rows(connection: sqlite3.Connection, sql: str) -> list[tuple]:
    return [tuple(row) for row in connection.execute(sql).fetchall()]


def test_parse_create_statements_extracts_columns_and_keys() -> None:
    specs = parse_create_statements(SCHEMA)
    assert [spec.name for spec in specs] == ["departments", "employees"]

    departments, employees = specs
    assert departments.column_names == ["dept_id", "dept_name"]
    assert departments.columns[0].primary_key is True
    assert departments.columns[1].nullable is False

    dept_id = next(column for column in employees.columns if column.name == "dept_id")
    assert dept_id.references == ("departments", "dept_id")
    assert employees.columns[1].kind == "text"
    assert employees.columns[3].kind == "real"
    assert employees.columns[4].kind == "date"
    assert employees.columns[5].kind == "bool"


def test_schema_dict_returns_tables_and_columns() -> None:
    assert schema_dict(SCHEMA) == {
        "departments": ["dept_id", "dept_name"],
        "employees": ["emp_id", "name", "dept_id", "salary", "hired_on", "active"],
    }


def test_build_database_creates_tables_and_rows() -> None:
    connection = build_database(SCHEMA, rows_per_table=6)
    try:
        assert table_names(connection) == ["departments", "employees"]
        assert _rows(connection, "SELECT COUNT(*) FROM departments") == [(6,)]
        assert _rows(connection, "SELECT COUNT(*) FROM employees") == [(6,)]
        assert "INT" in _rows(connection, "PRAGMA table_info(employees)")[0][2]
    finally:
        connection.close()


def test_inventory_demo_uses_pc_and_company_values() -> None:
    connection = build_database(INVENTORY_SCHEMA, rows_per_table=6)
    try:
        items = {row[0] for row in _rows(connection, "SELECT item_name FROM inv_detail")}
        suppliers = {row[0] for row in _rows(connection, "SELECT name FROM suppliers")}
        assert "PC" in items
        assert "Northwind Traders" in suppliers
    finally:
        connection.close()


def test_foreign_keys_reuse_parent_values() -> None:
    connection = build_database(SCHEMA, rows_per_table=6)
    try:
        orphan_count = connection.execute(
            """
            SELECT COUNT(*)
            FROM employees AS e
            LEFT JOIN departments AS d ON d.dept_id = e.dept_id
            WHERE e.dept_id IS NOT NULL AND d.dept_id IS NULL
            """
        ).fetchone()[0]
        assert orphan_count == 0
    finally:
        connection.close()


def test_nullable_columns_contain_nulls() -> None:
    connection = build_database(SCHEMA, rows_per_table=6)
    try:
        null_salaries = connection.execute(
            "SELECT COUNT(*) FROM employees WHERE salary IS NULL"
        ).fetchone()[0]
        null_dates = connection.execute(
            "SELECT COUNT(*) FROM employees WHERE hired_on IS NULL"
        ).fetchone()[0]
        assert null_salaries > 0
        assert null_dates > 0
    finally:
        connection.close()


def test_values_contain_duplicates() -> None:
    connection = build_database(SCHEMA, rows_per_table=6)
    try:
        duplicate_groups = connection.execute(
            """
            SELECT salary, COUNT(*) AS n
            FROM employees
            WHERE salary IS NOT NULL
            GROUP BY salary
            HAVING COUNT(*) > 1
            """
        ).fetchall()
        assert duplicate_groups
    finally:
        connection.close()


def test_generation_is_deterministic() -> None:
    first = build_database(SCHEMA, rows_per_table=5)
    second = build_database(SCHEMA, rows_per_table=5)
    try:
        query = "SELECT * FROM employees ORDER BY emp_id"
        assert _rows(first, query) == _rows(second, query)
    finally:
        first.close()
        second.close()


def test_wrong_query_returns_a_different_result() -> None:
    connection = build_database(SCHEMA, rows_per_table=6)
    try:
        active = _rows(connection, "SELECT name FROM employees WHERE active = 1")
        inactive = _rows(connection, "SELECT name FROM employees WHERE active = 0")
        assert active and inactive
        assert active != inactive
    finally:
        connection.close()


def test_reserved_identifiers_are_quoted() -> None:
    schema = """
    CREATE TABLE "order" (
        "select" INTEGER PRIMARY KEY,
        "from" TEXT,
        "group" REAL
    );
    """
    connection = build_database(schema, rows_per_table=3)
    try:
        assert table_names(connection) == ["order"]
        rows = _rows(connection, 'SELECT "select", "from", "group" FROM "order" ORDER BY "select"')
        assert len(rows) == 3
    finally:
        connection.close()


def test_invalid_schema_raises_fake_db_error() -> None:
    with pytest.raises(FakeDBError):
        build_database("this is not SQL")


def test_schema_without_create_table_raises() -> None:
    with pytest.raises(FakeDBError):
        parse_create_statements("SELECT 1;")


def test_rows_per_table_is_respected() -> None:
    connection = build_database(SCHEMA, rows_per_table=3)
    try:
        assert connection.execute("SELECT COUNT(*) FROM departments").fetchone()[0] == 3
    finally:
        connection.close()


def test_unique_and_autoincrement_schema_does_not_crash() -> None:
    schema = """
    CREATE TABLE t (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT UNIQUE
    );
    """
    connection = build_database(schema, rows_per_table=4)
    try:
        count = connection.execute("SELECT COUNT(*) FROM t").fetchone()[0]
        assert 1 <= count <= 4
    finally:
        connection.close()


def test_table_level_foreign_key_is_parsed() -> None:
    schema = """
    CREATE TABLE parents (id INTEGER PRIMARY KEY);
    CREATE TABLE children (
        id INTEGER PRIMARY KEY,
        parent_id INTEGER,
        FOREIGN KEY (parent_id) REFERENCES parents(id)
    );
    """
    specs = parse_create_statements(schema)
    child = next(spec for spec in specs if spec.name == "children")
    parent_id = next(column for column in child.columns if column.name == "parent_id")
    assert parent_id.references == ("parents", "id")

    connection = build_database(schema, rows_per_table=4)
    try:
        orphans = connection.execute(
            """
            SELECT COUNT(*) FROM children AS c
            LEFT JOIN parents AS p ON p.id = c.parent_id
            WHERE c.parent_id IS NOT NULL AND p.id IS NULL
            """
        ).fetchone()[0]
        assert orphans == 0
    finally:
        connection.close()


def test_extract_column_hints_maps_literals_to_columns() -> None:
    hints = extract_column_hints(
        "SELECT name FROM employees WHERE department = 'Sales' AND salary > 100"
    )
    assert hints["department"] == ["Sales"]
    assert hints["salary"][0] == 101
    assert 100 in hints["salary"]


def test_hint_sql_makes_gold_query_return_rows() -> None:
    schema = (
        "CREATE TABLE employees (id INTEGER PRIMARY KEY, name TEXT, department TEXT, salary REAL);"
    )
    gold = "SELECT name FROM employees WHERE department = 'Sales' AND salary > 100"
    connection = build_database(schema, rows_per_table=6, hint_sql=gold)
    try:
        assert connection.execute(gold).fetchall()
        plain = build_database(schema, rows_per_table=6)
        assert plain.execute(gold).fetchall() == []
        plain.close()
    finally:
        connection.close()
