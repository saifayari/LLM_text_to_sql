"""Tests for the semantic metadata loader and schema validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from app_core.semantic import (
    MetadataError,
    empty_metadata,
    load_metadata,
    metadata_from_dict,
    normalize_term,
    validate_against_schema,
)

ROOT = Path(__file__).resolve().parents[1]
DEMO_METADATA = ROOT / "metadata" / "demo_inventory.json"

DEMO_SCHEMA = """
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


def test_demo_metadata_loads_and_describes_the_demo_schema() -> None:
    metadata = load_metadata(DEMO_METADATA)

    assert metadata.version == 1
    assert metadata.database == "demo_inventory"
    assert metadata.dialect == "sqlite"
    assert set(metadata.tables) == {"inv_detail", "suppliers"}

    item_name = metadata.column("INV_DETAIL", "ITEM_NAME")
    assert item_name is not None
    assert "PC" in item_name.sample_values
    assert item_name.value_aliases["PC"] == ("personal computer", "desktop", "pc")

    definition = metadata.business_definition("total inventory value")
    assert definition is not None
    assert definition.name == "inventory_value"
    assert definition.required_tables == ("inv_detail",)
    assert definition.required_columns == ("quantity", "unit_price")

    rule = metadata.ambiguity("best supplier")
    assert rule is not None
    assert rule.name == "top_supplier"
    assert rule.question == "How should suppliers be ranked?"
    assert len(rule.options) == 3


def test_demo_metadata_matches_the_demo_schema() -> None:
    metadata = load_metadata(DEMO_METADATA)
    assert validate_against_schema(metadata, DEMO_SCHEMA) == []


def test_round_trip_preserves_semantic_content() -> None:
    metadata = load_metadata(DEMO_METADATA)
    restored = metadata_from_dict(metadata.to_dict())

    assert restored.database == metadata.database
    assert set(restored.tables) == set(metadata.tables)
    assert restored.table("inv_detail").description == metadata.table("inv_detail").description
    assert restored.business_definition("inventory value").definition == (
        metadata.business_definition("inventory value").definition
    )
    assert restored.ambiguity("top supplier").options == metadata.ambiguity("top supplier").options


def test_metadata_can_be_extended_to_another_domain() -> None:
    metadata = metadata_from_dict(
        {
            "version": 1,
            "database": "users",
            "tables": [
                {
                    "name": "people",
                    "description": "People known to the system.",
                    "synonyms": "customers",
                    "columns": [
                        {
                            "name": "email",
                            "description": "Contact address.",
                            "synonyms": ["mail", "e-mail"],
                            "sample_values": "alice@example.com",
                        }
                    ],
                }
            ],
            "business_definitions": [
                {
                    "name": "active_user",
                    "definition": "A person with at least one login.",
                    "synonyms": ["active customer"],
                }
            ],
            "ambiguities": [
                {
                    "name": "recent",
                    "terms": ["recent", "latest"],
                    "question": "Which time window should be used?",
                    "options": ["Last 7 days", "Last 30 days"],
                }
            ],
        }
    )

    assert metadata.table("PEOPLE") is not None
    assert metadata.column("people", "EMAIL") is not None
    assert metadata.business_definition("active customer") is not None
    assert metadata.ambiguity("latest") is not None
    assert metadata.ambiguity("latest").options[0].definition == "Last 7 days"


def test_missing_metadata_is_safe() -> None:
    metadata = empty_metadata()
    assert metadata.tables == {}
    assert metadata.business_definition("anything") is None
    assert metadata.ambiguity("anything") is None
    assert validate_against_schema(metadata, DEMO_SCHEMA) == []


def test_missing_metadata_file_raises_clear_error(tmp_path: Path) -> None:
    with pytest.raises(MetadataError, match="could not read metadata file"):
        load_metadata(tmp_path / "does-not-exist.json")


def test_invalid_json_raises_clear_error(tmp_path: Path) -> None:
    path = tmp_path / "broken.json"
    path.write_text('{"tables": ', encoding="utf-8")
    with pytest.raises(MetadataError, match="invalid JSON"):
        load_metadata(path)


def test_root_must_be_an_object(tmp_path: Path) -> None:
    path = tmp_path / "list.json"
    path.write_text("[]", encoding="utf-8")
    with pytest.raises(MetadataError, match="root"):
        load_metadata(path)


def test_invalid_metadata_structures_are_rejected() -> None:
    with pytest.raises(MetadataError, match="empty key"):
        metadata_from_dict({"tables": {"": {}}})

    with pytest.raises(MetadataError, match="sample_values"):
        metadata_from_dict(
            {"tables": {"t": {"columns": {"c": {"sample_values": [{"nested": 1}]}}}}}
        )

    with pytest.raises(MetadataError, match="from_table"):
        metadata_from_dict({"relationships": [{"from_column": "a"}]})

    with pytest.raises(MetadataError, match="version"):
        metadata_from_dict({"version": "1"})

    with pytest.raises(MetadataError, match="label"):
        metadata_from_dict(
            {"ambiguities": {"a": {"options": [{"definition": "x"}]}}}
        )


def test_stale_metadata_returns_warnings_instead_of_crashing() -> None:
    metadata = metadata_from_dict(
        {
            "tables": {
                "missing_table": {"columns": {"nope": {}}},
                "inv_detail": {"columns": {"missing_column": {}}},
            },
            "relationships": [
                {
                    "from_table": "inv_detail",
                    "from_column": "not_a_column",
                    "to_table": "missing_table",
                    "to_column": "id",
                }
            ],
            "business_definitions": {
                "bad_metric": {
                    "required_tables": ["missing_table"],
                    "required_columns": ["not_a_column"],
                }
            },
            "ambiguities": {
                "bad_rule": {
                    "terms": ["bad"],
                    "question": "Which one?",
                    "options": [{"label": "One", "definition": "missing_definition"}],
                }
            },
        }
    )

    issues = validate_against_schema(metadata, DEMO_SCHEMA)
    paths = {issue.path for issue in issues}

    assert "tables.missing_table" in paths
    assert "tables.inv_detail.columns.missing_column" in paths
    assert "relationships[0].from_column" in paths
    assert "relationships[0].to_table" in paths
    assert "business_definitions.bad_metric.required_tables" in paths
    assert "business_definitions.bad_metric.required_columns" in paths
    assert "ambiguities.bad_rule.options[0].definition" in paths
    assert all(issue.level == "warning" for issue in issues)


def test_empty_or_unparseable_schema_returns_a_warning() -> None:
    metadata = load_metadata(DEMO_METADATA)

    empty_issues = validate_against_schema(metadata, "")
    assert len(empty_issues) == 1
    assert empty_issues[0].level == "warning"
    assert empty_issues[0].path == "schema"

    invalid_issues = validate_against_schema(metadata, "this is not DDL")
    assert len(invalid_issues) == 1
    assert invalid_issues[0].path == "schema"


def test_term_normalization_handles_case_spacing_and_separators() -> None:
    assert normalize_term("  Total   Inventory-Value ") == "total inventory value"
    assert normalize_term("unit_price") == "unit price"
