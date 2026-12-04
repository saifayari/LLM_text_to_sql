"""Phase 5 helper tests (no model downloads, no invented metrics)."""

from __future__ import annotations

from pathlib import Path

from eval.benchmark_quant import _completion_tokens, file_size_bytes, tokens_per_second
from eval.error_analysis import (
    AMBIGUOUS_QUESTIONS,
    CATEGORIES,
    FRENCH_QUESTIONS,
    _is_syntactically_valid_single_select,
    _norm,
    classify_failure,
)
from eval.evaluate import _write_charts, _write_summary
from eval.llm_judge import _completion_text, parse_judge_output
from eval.perplexity import _example_text, _fmt

SCHEMA = "CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT, email TEXT);"
GOLD = "SELECT name FROM users;"


def test_perplexity_fmt_and_example_text() -> None:
    assert _fmt(None) == "TODO"
    assert _example_text({"text": "hello"}, None) == "hello"
    assert _example_text({"context": SCHEMA, "question": "q", "answer": GOLD}, None).startswith(
        "<|im_start|>system\n"
    )


def test_judge_parse() -> None:
    assert parse_judge_output('{"score": 4, "rationale": "ok"}') == (4, "ok")
    assert parse_judge_output('```json\n{"score": 5, "rationale": "great"}\n```') == (5, "great")
    assert parse_judge_output("score 3") == (3, "score 3")
    assert parse_judge_output("no score here") == (None, "no score here")
    assert parse_judge_output('{"score": 9}') == (None, "")
    assert parse_judge_output("") == (None, "")
    assert _completion_text({"choices": [{"message": {"content": "x"}}]}) == "x"


def test_error_taxonomy() -> None:
    assert len(CATEGORIES) >= 7
    assert len(AMBIGUOUS_QUESTIONS) == 20
    assert len(FRENCH_QUESTIONS) >= 5

    assert classify_failure({"execution_accuracy": True}) == "correct"
    assert (
        classify_failure({"predicted_sql": "UNANSWERABLE", "gold_sql": GOLD, "schema": SCHEMA})
        == "unanswerable_misuse"
    )
    assert (
        classify_failure({"predicted_sql": "SELECT FROM WHERE", "gold_sql": GOLD, "schema": SCHEMA})
        == "syntax_error"
    )
    assert (
        classify_failure(
            {
                "predicted_sql": "SELECT name FROM users; SELECT 1;",
                "gold_sql": GOLD,
                "schema": SCHEMA,
            }
        )
        == "syntax_error"
    )
    assert classify_failure(
        {
            "predicted_sql": "SELECT secret FROM users;",
            "gold_sql": GOLD,
            "schema": SCHEMA,
            "hallucinated_identifiers": ["secret"],
        }
    ) in {"hallucinated_identifier", "wrong_column"}
    assert _norm("SELECT   NAME FROM users;").lower().startswith("select name")
    assert _is_syntactically_valid_single_select(GOLD)
    assert not _is_syntactically_valid_single_select("SELECT 1; DROP TABLE users;")
    assert not _is_syntactically_valid_single_select("DROP TABLE users;")


def test_quant_helpers(tmp_path: Path) -> None:
    f = tmp_path / "x.gguf"
    f.write_bytes(b"x" * 10)
    assert file_size_bytes(f) == 10
    assert tokens_per_second(10, 2.0) == 5.0
    assert tokens_per_second(10, 0.0) is None
    assert _completion_tokens({"usage": {"completion_tokens": 7}}, "x") == 7
    assert _completion_tokens({}, "a b c") == 3


def test_write_summary_and_charts(tmp_path: Path) -> None:
    summaries = [
        {
            "config": "base_zero_shot",
            "execution_accuracy": 0.1,
            "exact_match": 0.1,
            "valid_sql_rate": 0.5,
            "hallucinated_identifier_rate": 0.2,
            "n": 300,
        },
        {
            "config": "fine_tuned_zero_shot",
            "execution_accuracy": 0.4,
            "exact_match": 0.2,
            "valid_sql_rate": 0.8,
            "hallucinated_identifier_rate": 0.05,
            "n": 300,
        },
    ]
    csv_path = _write_summary(tmp_path, summaries)
    assert csv_path.exists() and csv_path.name == "summary.csv"
    assert (
        (tmp_path / "summary.csv").read_text(encoding="utf-8").splitlines()[0].startswith("config,")
    )
    charts = _write_charts(summaries, tmp_path)
    assert (charts / "execution_accuracy.png").exists()
    assert (charts / "summary.png").exists()
