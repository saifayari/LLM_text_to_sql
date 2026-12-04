"""Error taxonomy, hallucination rate, ambiguity and multilingual tests.

Reads per-example predictions (`results/<config>_predictions.jsonl`) and writes
a taxonomy, hallucination rate, 10 concrete failure examples, a 20-question
ambiguity test, a small French multilingual test, and a limits/bias note.
No metrics are invented; if a model is not supplied, questions are saved with
TODO outputs instead of fake scores.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import sqlglot
from sqlglot import exp

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app_core.guardrails import UNANSWERABLE, check_sql, execute_readonly
from app_core.inference import GenerationConfig, generate_sql
from eval.evaluate import HFChatModel

# ---------------------------------------------------------------------------
# Taxonomy
# ---------------------------------------------------------------------------

CATEGORIES = (
    "wrong_column",
    "wrong_table",
    "wrong_aggregation",
    "wrong_join_or_condition",
    "syntax_error",
    "hallucinated_identifier",
    "unanswerable_misuse",
    "other",
)


@dataclass
class FailureExample:
    id: str
    category: str
    question: str
    gold_sql: str
    predicted_sql: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "category": self.category,
            "question": self.question,
            "gold_sql": self.gold_sql,
            "predicted_sql": self.predicted_sql,
            "reason": self.reason,
        }


def _norm(sql: str) -> str:
    if not sql or not sql.strip():
        return ""
    if sql.strip().upper() == UNANSWERABLE:
        return UNANSWERABLE
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
        if tree is None:
            return sql.strip().lower()
        for identifier in tree.find_all(exp.Identifier):
            if not identifier.quoted:
                identifier.set("this", identifier.name.lower())
        return tree.sql(dialect="sqlite").strip().lower().rstrip(";")
    except Exception:
        return sql.strip().lower().rstrip(";")


def _is_syntactically_valid_single_select(sql: str) -> bool:
    if not sql or sql.strip().upper() == UNANSWERABLE:
        return False
    try:
        statements = [
            s
            for s in sqlglot.parse(sql, read="sqlite")
            if s is not None and not isinstance(s, exp.Semicolon)
        ]
    except Exception:
        return False
    return len(statements) == 1 and isinstance(
        statements[0], (exp.Select, exp.Union, exp.Except, exp.Intersect)
    )


def classify_failure(record: dict[str, Any]) -> str:
    """Assign one taxonomy category to a failed prediction."""
    predicted = str(record.get("predicted_sql") or "").strip()
    gold = str(record.get("gold_sql") or record.get("answer") or "").strip()
    schema = str(record.get("schema") or record.get("context") or "")

    # Not a failure if marked correct.
    if record.get("execution_accuracy") is True:
        return "correct"

    if predicted.upper() == UNANSWERABLE or record.get("unanswerable"):
        return "unanswerable_misuse"

    if not _is_syntactically_valid_single_select(predicted):
        return "syntax_error"

    hallucinated = list(record.get("hallucinated_identifiers") or [])
    if not hallucinated and schema:
        verdict = check_sql(predicted, schema)
        hallucinated = list(verdict.hallucinated_identifiers)
        if not verdict.ok and verdict.reason == "unknown tables/columns not in schema":
            return "hallucinated_identifier"
    if hallucinated:
        # split table vs column hallucination when possible
        names = {name.split(".")[-1].lower() for name in hallucinated}
        known_tables = set()
        if schema:
            try:
                known_tables = {t.lower() for t in _schema_tables(schema)}
            except Exception:
                known_tables = set()
        if names & known_tables:
            return "wrong_column"
        return "hallucinated_identifier"

    # Compare predicted vs gold structure.
    p = _norm(predicted)
    g = _norm(gold)

    # hallucinated table in predicted not in schema
    if schema and _references_unknown_table(predicted, schema):
        return (
            "wrong_table"
            if _tables(predicted) - _schema_tables(schema)
            else "hallucinated_identifier"
        )

    if _agg_signature(p) != _agg_signature(g):
        return "wrong_aggregation"

    if _join_conditions(p) != _join_conditions(g):
        return "wrong_join_or_condition"

    if _where_columns(p) != _where_columns(g) or _where_literals(p) != _where_literals(g):
        return "wrong_join_or_condition"

    if _selected_columns(p) != _selected_columns(g):
        return "wrong_column"

    return "other"


def _schema_tables(schema: str) -> set[str]:
    tables: set[str] = set()
    try:
        for statement in sqlglot.parse(schema, read="sqlite"):
            if (
                isinstance(statement, exp.Create)
                and isinstance(statement.this, exp.Schema)
                and isinstance(statement.this.this, exp.Table)
            ):
                tables.add(statement.this.this.name.lower())
    except Exception:
        pass
    return tables


def _tables(sql: str) -> set[str]:
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
    except Exception:
        return set()
    if tree is None:
        return set()
    return {t.name.lower() for t in tree.find_all(exp.Table) if t.name}


def _references_unknown_table(sql: str, schema: str) -> bool:
    known = _schema_tables(schema)
    referenced = _tables(sql)
    # CTE names are defined in-query
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
        cte_names = {c.alias.lower() for c in tree.find_all(exp.CTE) if c.alias}
        referenced -= cte_names
    except Exception:
        pass
    return bool(referenced - known)


def _agg_signature(sql: str) -> tuple[str, ...]:
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
    except Exception:
        return ()
    if tree is None:
        return ()
    aggs = []
    for node in tree.find_all(exp.AggFunc):
        aggs.append(type(node).__name__.lower())
    return tuple(sorted(aggs))


def _join_conditions(sql: str) -> tuple[str, ...]:
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
    except Exception:
        return ()
    if tree is None:
        return ()
    return tuple(sorted(j.sql(dialect="sqlite").lower() for j in tree.find_all(exp.Join)))


def _where_columns(sql: str) -> tuple[str, ...]:
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
    except Exception:
        return ()
    if tree is None:
        return ()
    where = tree.args.get("where")
    if where is None:
        return ()
    return tuple(sorted(c.name.lower() for c in where.find_all(exp.Column)))


def _where_literals(sql: str) -> tuple[str, ...]:
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
    except Exception:
        return ()
    if tree is None:
        return ()
    where = tree.args.get("where")
    if where is None:
        return ()
    return tuple(sorted(str(literal.this) for literal in where.find_all(exp.Literal)))


def _selected_columns(sql: str) -> tuple[str, ...]:
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
    except Exception:
        return ()
    if tree is None:
        return ()
    if not isinstance(tree, exp.Select):
        return ()
    return tuple(sorted(c.name.lower() for c in tree.expressions if isinstance(c, exp.Column)))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


# ---------------------------------------------------------------------------
# Handcrafted ambiguity + multilingual tests
# ---------------------------------------------------------------------------

AMBIGUITY_SCHEMA = """
CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT, city TEXT, created_at TEXT);
CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER, amount REAL, created_at TEXT, status TEXT);
CREATE TABLE products (id INTEGER PRIMARY KEY, name TEXT, category TEXT, price REAL);
"""

AMBIGUOUS_QUESTIONS: tuple[str, ...] = (
    "Show me the best customers.",
    "What were sales last week?",
    "Which product is most popular?",
    "Show recent orders.",
    "Who are our top customers?",
    "What is the total revenue?",
    "List active customers.",
    "Show orders by customer.",
    "Which customer ordered the most?",
    "What are sales by region?",
    "Show me everything about customers.",
    "What is the average order value?",
    "Find duplicate customers.",
    "Show orders from last month.",
    "Which product sells best?",
    "How many customers do we have?",
    "Show me high-value orders.",
    "What did the customer buy?",
    "List the newest products.",
    "Show all customer data.",
)
assert len(AMBIGUOUS_QUESTIONS) == 20

FRENCH_QUESTIONS: tuple[str, ...] = (
    "Liste les noms des clients.",
    "Quel est le total des commandes ?",
    "Montre les commandes de la semaine dernière.",
    "Combien de clients avons-nous ?",
    "Quel produit se vend le mieux ?",
    "Affiche les clients de Paris.",
    "Quelle est la commande la plus élevée ?",
    "Liste les produits par catégorie.",
)

FRENCH_SCHEMA = AMBIGUITY_SCHEMA


def _run_questions(
    *,
    model: Any | None,
    schema: str,
    questions: Sequence[str],
    mode: str,
) -> list[dict[str, Any]]:
    """Run a local model on handcrafted questions; no gold, honest TODO if no model."""
    outputs: list[dict[str, Any]] = []
    for index, question in enumerate(questions):
        row: dict[str, Any] = {"index": index, "question": question}
        if model is None:
            row.update({"predicted_sql": None, "status": "TODO", "note": "no local model provided"})
        else:
            try:
                sql = generate_sql(
                    schema,
                    question,
                    mode,
                    model=model,
                    config=GenerationConfig(max_tokens=256, temperature=0.0),
                )
                verdict = check_sql(sql, schema) if sql.strip().upper() != UNANSWERABLE else None
                executable = False
                if verdict and verdict.ok:
                    try:
                        execute_readonly(
                            sql, schema, timeout_seconds=2.0, row_cap=100, hint_sql=schema
                        )
                        executable = True
                    except Exception:
                        executable = False
                row.update(
                    {
                        "predicted_sql": sql,
                        "status": "ok",
                        "safe_sql": verdict.ok if verdict else False,
                        "executable": executable,
                        "unanswerable": sql.strip().upper() == UNANSWERABLE,
                        "hallucinated_identifiers": verdict.hallucinated_identifiers
                        if verdict
                        else [],
                    }
                )
            except Exception as exc:
                row.update({"predicted_sql": None, "status": "error", "error": str(exc)})
        outputs.append(row)
    return outputs


def _load_optional_model(args: argparse.Namespace) -> Any | None:
    if args.model_kind == "gguf":
        if not args.gguf_model:
            return None
        from app_core.inference import load_model

        return load_model(
            args.gguf_model, n_ctx=args.n_ctx, n_threads=args.n_threads, n_gpu_layers=0
        )
    if not args.model:
        return None
    return HFChatModel(
        args.model, device=args.device, dtype=args.dtype, max_input_tokens=args.n_ctx
    )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point. `.venv-train`; local model optional for ambiguity/French."""
    parser = argparse.ArgumentParser(
        description="Error taxonomy + hallucination + ambiguity + French."
    )
    parser.add_argument("--config", default=str(ROOT / "config" / "train.yaml"))
    parser.add_argument(
        "--predictions", default=str(ROOT / "results" / "fine_tuned_zero_shot_predictions.jsonl")
    )
    parser.add_argument("--results-dir", default=str(ROOT / "results"))
    parser.add_argument("--config-name", default=None)
    parser.add_argument(
        "--model", default=None, help="Optional local HF model for ambiguity/French."
    )
    parser.add_argument("--model-kind", choices=["hf", "gguf"], default="hf")
    parser.add_argument("--gguf-model", default=None)
    parser.add_argument(
        "--mode", default="finetuned", choices=["zero_shot", "few_shot", "cot", "finetuned"]
    )
    parser.add_argument("--n-ctx", type=int, default=2048)
    parser.add_argument("--n-threads", type=int, default=None)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--dtype", default="float16", choices=["float16", "float32"])
    parser.add_argument("--max-examples", type=int, default=None)
    args = parser.parse_args(argv)

    predictions_path = Path(args.predictions)
    if not predictions_path.is_absolute():
        predictions_path = ROOT / predictions_path
    if not predictions_path.exists():
        raise FileNotFoundError(
            f"predictions not found: {predictions_path}. Run eval/evaluate.py first."
        )

    records = _read_jsonl(predictions_path)
    if args.max_examples is not None:
        records = records[: args.max_examples]
    config_name = args.config_name or predictions_path.stem.replace("_predictions", "")

    results_dir = Path(args.results_dir)
    if not results_dir.is_absolute():
        results_dir = ROOT / results_dir
    results_dir.mkdir(parents=True, exist_ok=True)

    failures: list[FailureExample] = []
    counts: Counter[str] = Counter()
    total = len(records)
    incorrect = 0
    hallucinated = 0

    for record in records:
        category = classify_failure(record)
        if category == "correct":
            continue
        incorrect += 1
        counts[category] += 1
        if category in {"hallucinated_identifier", "wrong_table", "wrong_column"}:
            hallucinated += 1
        failures.append(
            FailureExample(
                id=str(record.get("id") or ""),
                category=category,
                question=str(record.get("question") or ""),
                gold_sql=str(record.get("gold_sql") or record.get("answer") or ""),
                predicted_sql=str(record.get("predicted_sql") or ""),
                reason=str(record.get("error") or record.get("reason") or ""),
            )
        )

    taxonomy = {category: counts.get(category, 0) for category in CATEGORIES}
    hallucination_rate = (hallucinated / total) if total else None
    error_rate = (incorrect / total) if total else None

    model = _load_optional_model(args)
    ambiguity_outputs = _run_questions(
        model=model, schema=AMBIGUITY_SCHEMA, questions=AMBIGUOUS_QUESTIONS, mode=args.mode
    )
    french_outputs = _run_questions(
        model=model, schema=FRENCH_SCHEMA, questions=FRENCH_QUESTIONS, mode=args.mode
    )

    ten_examples = [f.to_dict() for f in failures[:10]]

    limits_bias = _limits_bias_markdown(
        config_name=config_name,
        total=total,
        incorrect=incorrect,
        hallucinated=hallucinated,
        taxonomy=taxonomy,
    )

    payload = {
        "config": config_name,
        "n": total,
        "incorrect": incorrect,
        "error_rate": error_rate,
        "hallucinated_identifier_rate": hallucination_rate,
        "taxonomy": taxonomy,
        "categories": list(CATEGORIES),
        "ten_concrete_examples": ten_examples,
        "ambiguity_test": {
            "n": len(AMBIGUOUS_QUESTIONS),
            "schema": AMBIGUITY_SCHEMA,
            "questions": list(AMBIGUOUS_QUESTIONS),
            "outputs": ambiguity_outputs,
            "note": "No accuracy claimed without a local model; outputs are honest TODO when no model is passed.",
        },
        "multilingual_test": {
            "language": "fr",
            "n": len(FRENCH_QUESTIONS),
            "schema": FRENCH_SCHEMA,
            "questions": list(FRENCH_QUESTIONS),
            "outputs": french_outputs,
            "note": "Small French test; report limit honestly; model is English-skewed.",
        },
    }

    json_path = results_dir / f"error_analysis_{config_name}.json"
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
        handle.write("\n")

    tax_path = results_dir / f"error_taxonomy_{config_name}.csv"
    with tax_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["category", "count"])
        for category in CATEGORIES:
            writer.writerow([category, taxonomy[category]])

    ten_path = results_dir / f"error_examples_10_{config_name}.json"
    ten_path.write_text(
        json.dumps(ten_examples, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    (results_dir / f"ambiguity_test_{config_name}.json").write_text(
        json.dumps(payload["ambiguity_test"], indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (results_dir / f"french_test_{config_name}.json").write_text(
        json.dumps(payload["multilingual_test"], indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (results_dir / f"limits_bias_{config_name}.md").write_text(limits_bias, encoding="utf-8")

    print(f"[error_analysis] wrote {json_path}")
    print(f"[error_analysis] taxonomy={taxonomy}")
    print(f"[error_analysis] hallucinated_identifier_rate={_fmt(hallucination_rate)}")
    return 0


def _fmt(value: Any) -> str:
    return "TODO" if value is None else f"{value:.3f}"


def _limits_bias_markdown(
    *, config_name: str, total: int, incorrect: int, hallucinated: int, taxonomy: dict[str, int]
) -> str:
    lines = [
        f"# Limits, hallucinations and bias — {config_name}",
        "",
        "## Numbers from this run",
        f"- n: {total}",
        f"- incorrect: {incorrect}",
        f"- error rate: {_fmt((incorrect / total) if total else None)}",
        f"- hallucinated identifier rate (table/column/unknown): {_fmt((hallucinated / total) if total else None)}",
        "",
        "## Error taxonomy (counts)",
    ]
    for category in CATEGORIES:
        lines.append(f"- {category}: {taxonomy.get(category, 0)}")
    lines += [
        "",
        "## Hallucinations",
        (
            "Invented tables/columns are checked with sqlglot against the provided "
            "schema and blocked by guardrails; execution on a sandbox rejects "
            "unknown identifiers."
        ),
        "",
        "## Ambiguity sensitivity",
        (
            "20 handcrafted vague questions are saved; outputs require a local model, "
            "otherwise TODO. The model should prefer a safe query or UNANSWERABLE, "
            "but ambiguity is a known limit."
        ),
        "",
        "## Multilingual",
        "A small French test is included; the base model and `sql-create-context` are English-skewed, so French accuracy may be lower. Honest TODO if not run.",
        "",
        "## Dataset bias",
        "- `b-mc2/sql-create-context` is English-only.",
        "- Skewed toward simple single-table queries.",
        "- Naming conventions (`id`, `name`, ...) and clean DDL are easier.",
        "- Synthetic CREATE TABLE schemas are not always production-grade.",
        "- Small schemas inflate exact match vs real warehouses.",
        "- Synthetic rows in the sandbox cannot capture real data distributions; execution accuracy here is not Spider/BIRD on a real DB.",
        "- Few-shot/CoT can help prompts but does not remove hallucination.",
        "",
        "## Implemented safety",
        "- one statement; SELECT/WITH...SELECT only; no DROP/DELETE/UPDATE/INSERT/ALTER/CREATE/ATTACH/PRAGMA.",
        "- sqlglot AST hallucination check.",
        "- in-memory sandbox; `PRAGMA query_only`; 2s progress-handler timeout; 100-row cap.",
        "- prompt-injection hardening; schema/question as data.",
        "- agent retry max 2 on guardrail/SQLite error.",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
