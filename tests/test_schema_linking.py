"""Tests for schema linking, compact context and opt-in prompt context."""

from __future__ import annotations

from pathlib import Path

import pytest

from app_core.inference import generate_sql
from app_core.prompts import build_messages
from app_core.semantic import (
    LinkerConfig,
    build_semantic_context,
    context_terms,
    link_schema,
    load_metadata,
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

SIMILAR_SCHEMA = """
CREATE TABLE orders (
    id INTEGER PRIMARY KEY,
    customer_name TEXT NOT NULL,
    order_date DATE
);
CREATE TABLE order_items (
    id INTEGER PRIMARY KEY,
    order_id INTEGER NOT NULL REFERENCES orders(id),
    product_name TEXT NOT NULL,
    quantity INTEGER NOT NULL
);
"""

PATH_SCHEMA = """
CREATE TABLE authors (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL
);
CREATE TABLE books (
    id INTEGER PRIMARY KEY,
    author_id INTEGER REFERENCES authors(id),
    title TEXT NOT NULL
);
CREATE TABLE sales (
    id INTEGER PRIMARY KEY,
    book_id INTEGER REFERENCES books(id),
    quantity INTEGER NOT NULL
);
"""


class CapturingModel:
    """Minimal llama.cpp-shaped model that records the prompt."""

    def __init__(self) -> None:
        self.messages: list[dict[str, str]] | None = None

    def create_chat_completion(self, **kwargs):  # type: ignore[no-untyped-def]
        self.messages = kwargs.get("messages")
        return {"choices": [{"message": {"content": "SELECT 1"}}]}


@pytest.fixture(scope="module")
def demo_metadata():
    return load_metadata(DEMO_METADATA)


def test_sample_value_links_inventory_table_and_column(demo_metadata) -> None:
    linked = link_schema("Show all the PC data.", DEMO_SCHEMA, demo_metadata)

    assert not linked.fallback
    assert linked.tables == ("inv_detail",)
    assert "item_name" in linked.matched_columns["inv_detail"]
    assert "PC" in linked.matched_terms
    assert "inv_detail" in linked.ddl
    assert linked.ddl.count("CREATE TABLE") == 1


def test_business_definition_links_required_columns(demo_metadata) -> None:
    linked = link_schema(
        "What is the total inventory value for each item?",
        DEMO_SCHEMA,
        demo_metadata,
    )

    assert not linked.fallback
    assert linked.tables == ("inv_detail",)
    assert "inventory_value" in linked.matched_definitions
    assert {"quantity", "unit_price"}.issubset(set(linked.matched_columns["inv_detail"]))


def test_supplier_question_keeps_join_table_and_relationship(demo_metadata) -> None:
    linked = link_schema(
        "Which supplier has the highest total inventory value?",
        DEMO_SCHEMA,
        demo_metadata,
    )

    assert not linked.fallback
    assert {"inv_detail", "suppliers"}.issubset(set(linked.tables))
    assert "supplier_id" in linked.matched_columns["inv_detail"]
    assert any(
        relationship.from_table == "inv_detail"
        and relationship.from_column == "supplier_id"
        and relationship.to_table == "suppliers"
        and relationship.to_column == "id"
        for relationship in linked.relationships
    )
    assert "suppliers" in linked.ddl


def test_required_definition_adds_clarification_join_tables(demo_metadata) -> None:
    linked = link_schema(
        "Which is the best supplier?",
        DEMO_SCHEMA,
        demo_metadata,
        required_definitions=("supplier_inventory_value",),
    )

    assert not linked.fallback
    assert {"inv_detail", "suppliers"}.issubset(set(linked.tables))
    assert "supplier_inventory_value" in linked.matched_definitions
    assert "supplier_id" in linked.matched_columns["inv_detail"]
    assert any(
        relationship.from_table == "inv_detail"
        and relationship.from_column == "supplier_id"
        and relationship.to_table == "suppliers"
        and relationship.to_column == "id"
        for relationship in linked.relationships
    )


def test_metadata_is_optional_for_name_linking() -> None:
    linked = link_schema("Show supplier names", DEMO_SCHEMA, None)

    assert not linked.fallback
    assert linked.tables == ("suppliers",)
    assert "name" in linked.matched_columns["suppliers"]


def test_no_strong_match_falls_back_to_the_full_schema(demo_metadata) -> None:
    linked = link_schema("Tell me a joke", DEMO_SCHEMA, demo_metadata)

    assert linked.fallback
    assert linked.fallback_reason
    assert set(linked.tables) == {"inv_detail", "suppliers"}
    assert linked.warnings
    assert "inv_detail" in linked.ddl
    assert "suppliers" in linked.ddl


def test_invalid_schema_falls_back_without_raising() -> None:
    linked = link_schema("Show PC data", "this is not DDL", None)

    assert linked.fallback
    assert linked.ddl == "this is not DDL"
    assert linked.tables == ()
    assert linked.warnings


def test_similar_table_names_prefer_the_specific_table() -> None:
    linked = link_schema("Show order item quantities", SIMILAR_SCHEMA, None)

    assert not linked.fallback
    assert linked.tables == ("order_items",)
    assert linked.ddl.count("CREATE TABLE") == 1


def test_relationship_expansion_adds_intermediate_table() -> None:
    linked = link_schema("Show authors and sales", PATH_SCHEMA, None)

    assert not linked.fallback
    assert set(linked.tables) == {"authors", "books", "sales"}
    assert "books" in linked.ddl
    assert len(linked.relationships) == 2


def test_context_contains_relationships_and_business_definitions(
    demo_metadata,
) -> None:
    linked = link_schema(
        "Which supplier has the highest total inventory value?",
        DEMO_SCHEMA,
        demo_metadata,
    )
    context = build_semantic_context(linked, demo_metadata)

    assert "Dialect: SQLite." in context
    assert "Relationships:" in context
    assert "inv_detail.supplier_id = suppliers.id" in context
    assert "Business definitions:" in context
    assert "inventory_value" in context
    assert "quantity * unit_price" in context


def test_context_without_metadata_is_empty_for_a_single_table(demo_metadata) -> None:
    linked = link_schema("Show all the PC data.", DEMO_SCHEMA, demo_metadata)

    assert linked.fallback is False
    assert build_semantic_context(linked, None) == ""


def test_linked_schema_to_dict_is_serialisable(demo_metadata) -> None:
    linked = link_schema(
        "Which supplier has the highest total inventory value?",
        DEMO_SCHEMA,
        demo_metadata,
    )
    payload = linked.to_dict()

    assert payload["tables"] == ["inv_detail", "suppliers"]
    assert payload["fallback"] is False
    assert payload["table_count"] == 2
    assert payload["relationships"][0]["from_column"] == "supplier_id"
    assert payload["matched_definitions"]


def test_context_terms_include_matched_business_definition(demo_metadata) -> None:
    linked = link_schema(
        "What is the total inventory value for each item?",
        DEMO_SCHEMA,
        demo_metadata,
    )

    terms = context_terms(linked, demo_metadata)
    assert "inventory_value" in terms
    assert "quantity" in linked.matched_columns["inv_detail"]


def test_context_respects_max_chars(demo_metadata) -> None:
    linked = link_schema(
        "Which supplier has the highest total inventory value?",
        DEMO_SCHEMA,
        demo_metadata,
    )
    context = build_semantic_context(linked, demo_metadata, max_chars=200)

    assert len(context) <= 200
    assert context.endswith("... (context truncated)")


def test_linker_config_rejects_invalid_values() -> None:
    with pytest.raises(ValueError):
        LinkerConfig(max_tables=0)
    with pytest.raises(ValueError):
        LinkerConfig(relative_score=1.5)
    with pytest.raises(ValueError):
        LinkerConfig(fuzzy_threshold=-0.1)


def test_prompt_context_is_opt_in_and_keeps_default_prompt_unchanged() -> None:
    plain = build_messages(DEMO_SCHEMA, "Which supplier?", "finetuned")
    contextual = build_messages(
        DEMO_SCHEMA,
        "Which supplier?",
        "finetuned",
        extra_context="Dialect: SQLite.",
    )

    assert "### Business context:" not in plain[-1]["content"]
    assert "### Business context:" in contextual[-1]["content"]
    assert contextual[-1]["content"].endswith("Which supplier?")


def test_generate_sql_forwards_extra_context() -> None:
    model = CapturingModel()
    generate_sql(
        DEMO_SCHEMA,
        "Which supplier?",
        "finetuned",
        model=model,
        extra_context="Dialect: SQLite.",
    )

    assert model.messages is not None
    assert "### Business context:" in model.messages[-1]["content"]
    assert "Dialect: SQLite." in model.messages[-1]["content"]
