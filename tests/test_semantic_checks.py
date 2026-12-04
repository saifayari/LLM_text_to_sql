"""Tests for advisory semantic checks."""

from __future__ import annotations

from pathlib import Path

from app_core.semantic import (
    check_semantic_sql,
    link_schema,
    load_metadata,
)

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


def test_definition_columns_are_reported_as_advisory_warning() -> None:
    metadata = _metadata()
    linked = link_schema(
        "What is the total inventory value for each item?",
        SCHEMA,
        metadata,
    )

    result = check_semantic_sql(
        "SELECT item_name FROM inv_detail",
        linked,
        metadata,
    )

    assert result.warnings
    assert any("inventory_value" in warning for warning in result.warnings)
    assert any("quantity" in warning for warning in result.warnings)
    assert any("unit_price" in warning for warning in result.warnings)
    assert result.tables == ("inv_detail",)


def test_definition_columns_used_do_not_warn() -> None:
    metadata = _metadata()
    linked = link_schema(
        "What is the total inventory value for each item?",
        SCHEMA,
        metadata,
    )

    result = check_semantic_sql(
        "SELECT item_name, SUM(quantity * unit_price) AS total FROM inv_detail GROUP BY item_name",
        linked,
        metadata,
    )

    assert result.warnings == ()
    assert result.columns == ("item_name", "quantity", "unit_price")


def test_star_does_not_trigger_missing_column_warnings() -> None:
    metadata = _metadata()
    linked = link_schema(
        "What is the total inventory value for each item?",
        SCHEMA,
        metadata,
    )

    result = check_semantic_sql("SELECT * FROM inv_detail", linked, metadata)

    assert result.warnings == ()


def test_count_star_does_not_hide_missing_definition_columns() -> None:
    metadata = _metadata()
    linked = link_schema(
        "What is the total inventory value for each item?",
        SCHEMA,
        metadata,
    )

    result = check_semantic_sql(
        "SELECT item_name, COUNT(*) FROM inv_detail GROUP BY item_name",
        linked,
        metadata,
    )

    assert any("quantity" in warning for warning in result.warnings)
    assert any("unit_price" in warning for warning in result.warnings)


def test_sql_outside_linked_subset_warns() -> None:
    metadata = _metadata()
    linked = link_schema("Show all the PC data.", SCHEMA, metadata)
    assert linked.tables == ("inv_detail",)

    result = check_semantic_sql("SELECT name FROM suppliers", linked, metadata)

    assert result.warnings
    assert any("does not reference" in warning for warning in result.warnings)
    assert any("outside the linked prompt subset" in warning for warning in result.warnings)


def test_unanswerable_and_invalid_sql_are_handled_without_raising() -> None:
    metadata = _metadata()
    linked = link_schema("Show all the PC data.", SCHEMA, metadata)

    assert check_semantic_sql("UNANSWERABLE", linked, metadata).warnings == ()
    invalid = check_semantic_sql("SELECT * FROM", linked, metadata)
    assert invalid.warnings
    assert any("could not parse" in warning for warning in invalid.warnings)


def test_result_to_dict_is_json_ready() -> None:
    metadata = _metadata()
    linked = link_schema("Show all the PC data.", SCHEMA, metadata)

    result = check_semantic_sql("SELECT item_name FROM inv_detail", linked, metadata)

    payload = result.to_dict()
    assert payload["warnings"] == []
    assert payload["tables"] == ["inv_detail"]
    assert payload["columns"] == ["item_name"]
