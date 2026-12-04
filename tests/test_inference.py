"""Tests for local llama.cpp inference (no external API, no GGUF needed)."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest

from app_core.inference import (
    GenerationConfig,
    InferenceError,
    ModelLoadingError,
    generate_sql,
    load_model,
)
from app_core.prompts import UNANSWERABLE

SCHEMA = "CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT);"


class FakeModel:
    """Minimal llama.cpp-shaped fake."""

    def __init__(self, content: str) -> None:
        self.content = content
        self.last_messages: list[dict[str, str]] | None = None
        self.last_kwargs: dict | None = None

    def create_chat_completion(self, **kwargs):  # type: ignore[no-untyped-def]
        self.last_kwargs = kwargs
        self.last_messages = kwargs.get("messages")
        return {"choices": [{"message": {"content": self.content}}]}


def test_generate_sql_uses_chat_completion_and_parses_output() -> None:
    model = FakeModel("```sql\nSELECT name FROM users;\n```")
    sql = generate_sql(SCHEMA, "List names", "zero_shot", model=model)
    assert sql == "SELECT name FROM users"
    assert model.last_messages is not None
    assert model.last_messages[0]["role"] == "system"
    assert model.last_kwargs is not None
    assert model.last_kwargs["temperature"] == 0.0
    assert model.last_kwargs["max_tokens"] == 256
    assert model.last_kwargs["messages"][-1]["content"].endswith("List names")


def test_generate_sql_mode_is_forwarded() -> None:
    model = FakeModel("SELECT name FROM users;")
    generate_sql(SCHEMA, "List names", "few_shot", model=model)
    assert model.last_messages is not None
    assert len(model.last_messages) == 8  # system + 3 shot pairs + question

    model = FakeModel("<reasoning>x</reasoning><sql>SELECT name FROM users;</sql>")
    sql = generate_sql(SCHEMA, "List names", "cot", model=model)
    assert sql == "SELECT name FROM users"


def test_generate_sql_unknown_mode_rejected() -> None:
    with pytest.raises(ValueError):
        generate_sql(SCHEMA, "q", "not_a_mode", model=FakeModel("SELECT 1"))  # type: ignore[arg-type]


def test_generate_sql_unanswerable() -> None:
    assert generate_sql(SCHEMA, "q", "zero_shot", model=FakeModel(UNANSWERABLE)) == UNANSWERABLE


def test_generate_sql_custom_config() -> None:
    model = FakeModel("SELECT 1")
    config = GenerationConfig(max_tokens=64, temperature=0.0, repeat_penalty=1.0, seed=7)
    generate_sql(SCHEMA, "q", "finetuned", model=model, config=config)
    assert model.last_kwargs is not None
    assert model.last_kwargs["max_tokens"] == 64
    assert model.last_kwargs["repeat_penalty"] == 1.0
    assert model.last_kwargs["seed"] == 7


def test_generate_sql_feedback_appended_as_data() -> None:
    model = FakeModel("SELECT name FROM users;")
    generate_sql(SCHEMA, "q", "zero_shot", model=model, feedback="no such column: foo")
    assert model.last_messages is not None
    assert "Previous attempt failed" in model.last_messages[-1]["content"]
    assert "no such column: foo" in model.last_messages[-1]["content"]
    assert model.last_messages[0]["content"].startswith("Output ONLY one SQLite SELECT query")


def test_generate_sql_requires_model_or_path() -> None:
    with pytest.raises(ModelLoadingError):
        generate_sql(SCHEMA, "q", "zero_shot")


def test_load_model_missing_file(tmp_path: Path) -> None:
    with pytest.raises(ModelLoadingError):
        load_model(tmp_path / "nope.gguf")


def test_load_model_rejects_non_gguf(tmp_path: Path) -> None:
    p = tmp_path / "model.bin"
    p.write_text("x")
    with pytest.raises(ModelLoadingError):
        load_model(p)


def test_generation_failure_raises_inference_error() -> None:
    class Boom:
        def create_chat_completion(self, **kwargs):  # type: ignore[no-untyped-def]
            raise RuntimeError("boom")

    with pytest.raises(InferenceError):
        generate_sql(SCHEMA, "q", "zero_shot", model=Boom())


def test_concurrent_generation_is_serialized() -> None:
    """llama.cpp must never be called from two threads at once."""

    class SlowModel:
        def __init__(self) -> None:
            self.active = 0
            self.max_active = 0
            self._guard = threading.Lock()

        def create_chat_completion(self, **kwargs):  # type: ignore[no-untyped-def]
            with self._guard:
                self.active += 1
                self.max_active = max(self.max_active, self.active)
            time.sleep(0.1)
            with self._guard:
                self.active -= 1
            return {"choices": [{"message": {"content": "SELECT 1"}}]}

    model = SlowModel()
    barrier = threading.Barrier(2)
    errors: list[BaseException] = []

    def worker() -> None:
        try:
            barrier.wait()
            generate_sql(SCHEMA, "q", "zero_shot", model=model)
        except BaseException as exc:  # pragma: no cover - defensive
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5)

    assert not errors
    assert model.max_active == 1
