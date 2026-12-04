"""Tests for metadata-driven clarification detection and resolution."""

from __future__ import annotations

from pathlib import Path

import pytest

from app_core.semantic import (
    apply_clarification,
    detect_clarifications,
    load_metadata,
    metadata_from_dict,
    resolve_clarification,
)

ROOT = Path(__file__).resolve().parents[1]
DEMO_METADATA = ROOT / "metadata" / "demo_inventory.json"


@pytest.fixture(scope="module")
def demo_metadata():
    return load_metadata(DEMO_METADATA)


def test_unresolved_ambiguity_returns_clarification_request(demo_metadata) -> None:
    result = detect_clarifications("Which is the best supplier?", demo_metadata)

    assert result.needs_clarification
    request = result.first_unresolved
    assert request is not None
    assert request.rule == "top_supplier"
    assert request.matched_term == "best supplier"
    assert request.question == "How should suppliers be ranked?"
    assert [option.definition for option in request.options] == [
        "supplier_inventory_value",
        "inventory_row_count",
        "units_in_stock",
    ]
    assert all(option.resolved_definition is not None for option in request.options)
    assert request.to_dict()["needs_clarification"] is True


def test_question_with_documented_interpretation_is_already_resolved(
    demo_metadata,
) -> None:
    result = detect_clarifications(
        "Which is the best supplier by total inventory value?",
        demo_metadata,
    )

    assert not result.needs_clarification
    assert len(result.requests) == 1
    resolved = result.requests[0].resolved_option
    assert resolved is not None
    assert resolved.definition == "supplier_inventory_value"
    assert resolved.resolved_definition is not None
    assert result.first_unresolved is None


def test_unambiguous_question_has_no_requests(demo_metadata) -> None:
    result = detect_clarifications("Show all the PC data.", demo_metadata)

    assert result.requests == ()
    assert not result.needs_clarification
    assert result.first_unresolved is None


def test_metadata_is_optional_for_clarification() -> None:
    result = detect_clarifications("Which is the best supplier?", None)

    assert result.requests == ()
    assert not result.needs_clarification


def test_multiple_ambiguities_are_reported() -> None:
    metadata = metadata_from_dict(
        {
            "ambiguities": {
                "recent": {
                    "terms": ["recent", "latest"],
                    "question": "Which time window should be used?",
                    "options": [{"label": "Last 7 days", "definition": "last_7_days"}],
                },
                "top": {
                    "terms": ["best", "top"],
                    "question": "Which ranking should be used?",
                    "options": [{"label": "Highest value", "definition": "highest_value"}],
                },
            }
        }
    )
    result = detect_clarifications("Show the best recent records", metadata)

    assert result.needs_clarification
    assert len(result.requests) == 2
    assert result.first_unresolved is not None
    assert result.first_unresolved.rule in {"recent", "top"}


def test_stale_option_definition_produces_a_warning() -> None:
    metadata = metadata_from_dict(
        {
            "ambiguities": {
                "vague": {
                    "terms": ["vague"],
                    "question": "Which meaning should be used?",
                    "options": [{"label": "Missing", "definition": "not_defined"}],
                }
            }
        }
    )
    result = detect_clarifications("Show the vague result", metadata)

    assert result.needs_clarification
    assert result.warnings
    request = result.first_unresolved
    assert request is not None
    assert request.options[0].resolved_definition is None
    assert request.warnings


def test_resolve_clarification_by_label_and_definition(demo_metadata) -> None:
    result = detect_clarifications("Which is the best supplier?", demo_metadata)
    request = result.first_unresolved
    assert request is not None

    by_label = resolve_clarification("Which is the best supplier?", request, "Most units in stock")
    assert by_label.option.definition == "units_in_stock"
    assert by_label.option.resolved_definition is not None
    assert "Selected interpretation: Most units in stock" in by_label.context
    assert "Total number of units in inventory." in by_label.context
    assert "Required columns: quantity" in by_label.context

    by_definition = apply_clarification(
        "Which is the best supplier?",
        request,
        "supplier_inventory_value",
    )
    assert by_definition.option.label == "Highest total inventory value"
    assert "SUM(quantity * unit_price) grouped by supplier" in by_definition.context


def test_unknown_clarification_selection_is_rejected(demo_metadata) -> None:
    result = detect_clarifications("Which is the best supplier?", demo_metadata)
    request = result.first_unresolved
    assert request is not None

    with pytest.raises(ValueError, match="unknown clarification selection"):
        resolve_clarification("Which is the best supplier?", request, "not an option")

    with pytest.raises(ValueError, match="selection must not be empty"):
        resolve_clarification("Which is the best supplier?", request, "   ")


def test_empty_question_returns_a_warning(demo_metadata) -> None:
    result = detect_clarifications("   ", demo_metadata)

    assert result.requests == ()
    assert result.warnings == ("question is empty",)


def test_clarification_result_is_serialisable(demo_metadata) -> None:
    result = detect_clarifications("Which is the best supplier?", demo_metadata)
    payload = result.to_dict()

    assert payload["needs_clarification"] is True
    assert payload["first_unresolved"]["rule"] == "top_supplier"
    assert payload["requests"][0]["options"][0]["definition"] == "supplier_inventory_value"
