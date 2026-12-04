"""Deterministic evaluation for the optional semantic layer.

This is not a SQL-generation accuracy benchmark. It runs no model and executes no
SQL. It measures schema-linking behaviour, clarification behaviour and advisory
semantic-check behaviour on a small, curated regression set using the demo
metadata. Structural guardrails and read-only execution remain covered by the
main test suite.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app_core.semantic import (  # noqa: E402
    LinkerConfig,
    SemanticMetadata,
    build_semantic_context,
    check_semantic_sql,
    detect_clarifications,
    link_schema,
    load_metadata,
)

DEMO_SCHEMA = """CREATE TABLE inv_detail (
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


@dataclass(frozen=True)
class LinkingCase:
    name: str
    question: str
    expected_tables: tuple[str, ...] = ()
    expected_definitions: tuple[str, ...] = ()
    expected_fallback: bool = False


@dataclass(frozen=True)
class ClarificationCase:
    name: str
    question: str
    expected_needs: bool
    expected_rule: str | None = None
    expected_resolved_option: str | None = None


@dataclass(frozen=True)
class SemanticCheckCase:
    name: str
    question: str
    sql: str
    expected_warning_terms: tuple[str, ...] = ()


LINKING_CASES: tuple[LinkingCase, ...] = (
    LinkingCase(
        name="pc_sample_value",
        question="Show all the PC data.",
        expected_tables=("inv_detail",),
    ),
    LinkingCase(
        name="product_synonym",
        question="Show all products.",
        expected_tables=("inv_detail",),
    ),
    LinkingCase(
        name="inventory_value_definition",
        question="What is the total inventory value for each item?",
        expected_tables=("inv_detail",),
        expected_definitions=("inventory_value",),
    ),
    LinkingCase(
        name="supplier_join",
        question="Which supplier has the highest total inventory value?",
        expected_tables=("inv_detail", "suppliers"),
        expected_definitions=("supplier_inventory_value",),
    ),
    LinkingCase(
        name="no_schema_match_fallback",
        question="What is the capital of France?",
        expected_fallback=True,
    ),
)

CLARIFICATION_CASES: tuple[ClarificationCase, ...] = (
    ClarificationCase(
        name="unresolved_best_supplier",
        question="Which is the best supplier?",
        expected_needs=True,
        expected_rule="top_supplier",
    ),
    ClarificationCase(
        name="resolved_best_supplier_by_value",
        question="Which supplier has the highest total inventory value?",
        expected_needs=False,
        expected_rule="top_supplier",
        expected_resolved_option="Highest total inventory value",
    ),
    ClarificationCase(
        name="no_ambiguity",
        question="Show all PC data.",
        expected_needs=False,
    ),
)

CHECK_CASES: tuple[SemanticCheckCase, ...] = (
    SemanticCheckCase(
        name="definition_columns_used",
        question="What is the total inventory value for each item?",
        sql=(
            "SELECT item_name, SUM(quantity * unit_price) AS total "
            "FROM inv_detail GROUP BY item_name"
        ),
    ),
    SemanticCheckCase(
        name="definition_columns_missing",
        question="What is the total inventory value for each item?",
        sql="SELECT item_name FROM inv_detail",
        expected_warning_terms=("inventory_value", "quantity", "unit_price"),
    ),
    SemanticCheckCase(
        name="star_covers_columns",
        question="What is the total inventory value for each item?",
        sql="SELECT * FROM inv_detail",
    ),
    SemanticCheckCase(
        name="sql_outside_linked_subset",
        question="Show all the PC data.",
        sql="SELECT name FROM suppliers",
        expected_warning_terms=("outside the linked prompt subset",),
    ),
    SemanticCheckCase(
        name="unanswerable_is_not_a_warning",
        question="Show all the PC data.",
        sql="UNANSWERABLE",
    ),
    SemanticCheckCase(
        name="unparseable_sql_is_advisory_warning",
        question="Show all the PC data.",
        sql="SELECT * FROM",
        expected_warning_terms=("could not parse",),
    ),
)


def _norm(values: Sequence[str]) -> tuple[str, ...]:
    return tuple(sorted({value.strip().lower() for value in values if value.strip()}))


def evaluate_schema_linking(
    metadata: SemanticMetadata,
    schema: str = DEMO_SCHEMA,
) -> list[dict[str, Any]]:
    """Evaluate linking and context outputs for curated questions."""
    records: list[dict[str, Any]] = []
    for case in LINKING_CASES:
        linked = link_schema(case.question, schema, metadata)
        context = build_semantic_context(linked, metadata)
        actual_tables = _norm(linked.tables)
        actual_definitions = _norm(linked.matched_definitions)
        tables_ok = set(_norm(case.expected_tables)).issubset(actual_tables)
        definitions_ok = set(_norm(case.expected_definitions)).issubset(actual_definitions)
        fallback_ok = linked.fallback == case.expected_fallback
        passed = tables_ok and definitions_ok and fallback_ok
        records.append(
            {
                "component": "schema_linking",
                "name": case.name,
                "question": case.question,
                "passed": passed,
                "expected_tables": list(case.expected_tables),
                "actual_tables": list(linked.tables),
                "tables_ok": tables_ok,
                "expected_definitions": list(case.expected_definitions),
                "actual_definitions": list(linked.matched_definitions),
                "definitions_ok": definitions_ok,
                "expected_fallback": case.expected_fallback,
                "actual_fallback": linked.fallback,
                "fallback_ok": fallback_ok,
                "fallback_reason": linked.fallback_reason,
                "matched_terms": list(linked.matched_terms),
                "context_chars": len(context),
                "warnings": list(linked.warnings),
                "linked": linked.to_dict(),
            }
        )
    return records


def evaluate_clarification(
    metadata: SemanticMetadata,
) -> list[dict[str, Any]]:
    """Evaluate deterministic ambiguity detection."""
    records: list[dict[str, Any]] = []
    for case in CLARIFICATION_CASES:
        result = detect_clarifications(case.question, metadata)
        matching = None
        if case.expected_rule is not None:
            matching = next(
                (request for request in result.requests if request.rule == case.expected_rule),
                None,
            )
        actual_resolved_option = (
            matching.resolved_option.label
            if matching is not None and matching.resolved_option is not None
            else None
        )
        needs_ok = result.needs_clarification == case.expected_needs
        rule_ok = case.expected_rule is None or matching is not None
        option_ok = (
            case.expected_resolved_option is None
            or actual_resolved_option == case.expected_resolved_option
        )
        passed = needs_ok and rule_ok and option_ok
        records.append(
            {
                "component": "clarification",
                "name": case.name,
                "question": case.question,
                "passed": passed,
                "expected_needs": case.expected_needs,
                "actual_needs": result.needs_clarification,
                "needs_ok": needs_ok,
                "expected_rule": case.expected_rule,
                "actual_rules": [request.rule for request in result.requests],
                "rule_ok": rule_ok,
                "expected_resolved_option": case.expected_resolved_option,
                "actual_resolved_option": actual_resolved_option,
                "option_ok": option_ok,
                "warnings": list(result.warnings),
                "requests": [request.to_dict() for request in result.requests],
            }
        )
    return records


def evaluate_semantic_checks(
    metadata: SemanticMetadata,
    schema: str = DEMO_SCHEMA,
) -> list[dict[str, Any]]:
    """Evaluate advisory warnings; no case expects blocking behaviour."""
    records: list[dict[str, Any]] = []
    for case in CHECK_CASES:
        linked = link_schema(case.question, schema, metadata)
        result = check_semantic_sql(case.sql, linked, metadata)
        warning_text = "\n".join(result.warnings).lower()
        expected_terms = tuple(term.lower() for term in case.expected_warning_terms)
        if expected_terms:
            warnings_ok = all(term in warning_text for term in expected_terms)
        else:
            warnings_ok = not result.warnings
        passed = warnings_ok
        records.append(
            {
                "component": "semantic_checks",
                "name": case.name,
                "question": case.question,
                "sql": case.sql,
                "passed": passed,
                "expected_warning_terms": list(case.expected_warning_terms),
                "actual_warnings": list(result.warnings),
                "warnings_ok": warnings_ok,
                "non_blocking": True,
                "tables": list(result.tables),
                "columns": list(result.columns),
                "linked_tables": list(linked.tables),
                "linked_definitions": list(linked.matched_definitions),
            }
        )
    return records


def _summary_rows(records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    components = sorted({str(record["component"]) for record in records})
    rows: list[dict[str, Any]] = []
    for component in components:
        subset = [record for record in records if record["component"] == component]
        passed = sum(1 for record in subset if record["passed"])
        n = len(subset)
        rows.append(
            {
                "component": component,
                "n": n,
                "passed": passed,
                "pass_rate": round(passed / n, 6) if n else 0.0,
            }
        )
    return rows


def run_semantic_eval(
    root: str | Path = ROOT,
    *,
    metadata_path: str | Path | None = None,
    schema: str = DEMO_SCHEMA,
) -> dict[str, Any]:
    """Run the deterministic semantic regression evaluation."""
    root_path = Path(root)
    metadata_file = (
        Path(metadata_path)
        if metadata_path is not None
        else root_path / "metadata" / "demo_inventory.json"
    )
    metadata = load_metadata(metadata_file)
    root_path = Path(root).resolve()
    try:
        metadata_display = str(metadata_file.resolve().relative_to(root_path))
    except ValueError:
        metadata_display = str(metadata_file)
    linking = evaluate_schema_linking(metadata, schema)
    clarification = evaluate_clarification(metadata)
    checks = evaluate_semantic_checks(metadata, schema)
    records = [*linking, *clarification, *checks]
    summary = _summary_rows(records)
    total = len(records)
    passed = sum(1 for record in records if record["passed"])
    linker_config = LinkerConfig()
    payload: dict[str, Any] = {
        "name": "semantic_v1",
        "generated_by": "eval/semantic_eval.py",
        "model_called": False,
        "sql_executed": False,
        "execution_accuracy_measured": False,
        "semantic_warnings_are_blocking": False,
        "metadata_path": metadata_display,
        "dialect": metadata.dialect,
        "schema": schema,
        "linker_config": {
            "max_tables": linker_config.max_tables,
            "min_table_score": linker_config.min_table_score,
            "relative_score": linker_config.relative_score,
            "fuzzy_threshold": linker_config.fuzzy_threshold,
        },
        "summary": summary,
        "n": total,
        "passed": passed,
        "overall_pass_rate": round(passed / total, 6) if total else 0.0,
        "records": records,
        "notes": [
            "Curated regression set; not a model-quality or SQL execution-accuracy benchmark.",
            "Semantic warnings are advisory only; structural guardrails remain blocking.",
            "No fine-tuned model is called; no baseline artifacts are overwritten.",
        ],
    }
    return payload


def write_semantic_eval(payload: dict[str, Any], output_dir: str | Path) -> list[Path]:
    """Write JSON, CSV, JSONL and Markdown artifacts; never touch baseline results."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []

    json_path = out / "semantic_eval.json"
    json_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    paths.append(json_path)

    summary_path = out / "summary.csv"
    with summary_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["component", "n", "passed", "pass_rate"],
        )
        writer.writeheader()
        writer.writerows(payload["summary"])
    paths.append(summary_path)

    cases_path = out / "cases.jsonl"
    with cases_path.open("w", encoding="utf-8") as handle:
        for record in payload["records"]:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    paths.append(cases_path)

    config_path = out / "config.json"
    config = {key: value for key, value in payload.items() if key != "records"}
    config_path.write_text(
        json.dumps(config, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    paths.append(config_path)

    md_path = out / "summary.md"
    lines = [
        "# Semantic evaluation v1",
        "",
        f"- Cases: {payload['n']}",
        f"- Passed: {payload['passed']}",
        f"- Overall pass rate: {payload['overall_pass_rate']:.3f}",
        "- Model called: `false`",
        "- SQL executed: `false`",
        "- Execution accuracy measured: `false`",
        "- Semantic warnings blocking: `false`",
        "",
        "| Component | n | Passed | Pass rate |",
        "|---|---:|---:|---:|",
    ]
    for row in payload["summary"]:
        lines.append(
            f"| {row['component']} | {row['n']} | {row['passed']} | {row['pass_rate']:.3f} |"
        )
    lines.extend(
        [
            "",
            "This is a deterministic regression test for schema linking, clarification and advisory semantic checks.",
            "It is **not** SQL-generation accuracy, execution accuracy, or evidence that a model will not make semantic errors.",
            "Structural validation and read-only execution safeguards remain unchanged.",
        ]
    )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    paths.append(md_path)

    return paths


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=str(ROOT))
    parser.add_argument("--metadata", default=None)
    parser.add_argument(
        "--schema-file",
        default=None,
        help="SQLite DDL file; defaults to the bundled demo schema.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output directory; defaults to results/semantic_v1 under --root.",
    )
    args = parser.parse_args(argv)

    root = Path(args.root)
    schema = DEMO_SCHEMA
    if args.schema_file is not None:
        schema = Path(args.schema_file).read_text(encoding="utf-8")
    output = Path(args.output) if args.output is not None else root / "results" / "semantic_v1"
    payload = run_semantic_eval(root, metadata_path=args.metadata, schema=schema)
    paths = write_semantic_eval(payload, output)
    print(f"Wrote {len(paths)} artifacts to {output}")
    print(f"Semantic regression cases: {payload['passed']}/{payload['n']} passed")
    return 0 if payload["passed"] == payload["n"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
