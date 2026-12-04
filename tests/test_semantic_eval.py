"""Tests for the deterministic semantic evaluation harness."""

from __future__ import annotations

from pathlib import Path

from eval.semantic_eval import run_semantic_eval, write_semantic_eval

ROOT = Path(__file__).resolve().parents[1]


def test_run_semantic_eval_is_deterministic_and_not_model_accuracy() -> None:
    first = run_semantic_eval(ROOT)
    second = run_semantic_eval(ROOT)

    assert first["name"] == "semantic_v1"
    assert first["model_called"] is False
    assert first["sql_executed"] is False
    assert first["execution_accuracy_measured"] is False
    assert first["semantic_warnings_are_blocking"] is False
    assert first["passed"] == first["n"]
    assert first == second
    assert {row["component"] for row in first["summary"]} == {
        "schema_linking",
        "clarification",
        "semantic_checks",
    }


def test_write_semantic_eval_writes_under_output_dir_without_overwriting_inputs(
    tmp_path: Path,
) -> None:
    payload = run_semantic_eval(ROOT)
    out = tmp_path / "semantic_v1"

    paths = write_semantic_eval(payload, out)

    assert out.exists()
    names = {path.name for path in paths}
    assert names == {
        "semantic_eval.json",
        "summary.csv",
        "cases.jsonl",
        "config.json",
        "summary.md",
    }
    assert (out / "semantic_eval.json").exists()
    assert (
        (out / "summary.csv").read_text(encoding="utf-8").splitlines()[0].startswith("component,")
    )
    assert len((out / "cases.jsonl").read_text(encoding="utf-8").splitlines()) == payload["n"]
    markdown = (out / "summary.md").read_text(encoding="utf-8")
    assert "not" in markdown.lower()
    assert "execution accuracy" in markdown.lower()
