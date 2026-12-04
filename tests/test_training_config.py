"""Pure-Python tests for training config, checkpoint resume and merge paths."""

from __future__ import annotations

import json
from pathlib import Path

from train.finetune_qlora import (
    _latest_checkpoint,
    _prepare_record,
    _read_jsonl,
    _render_messages,
    _resolve_resume,
)
from train.merge_lora import _base_model, _read_adapter_config, _resolve_merged_dir


def test_latest_checkpoint_numeric(tmp_path: Path) -> None:
    (tmp_path / "checkpoint-100").mkdir()
    (tmp_path / "checkpoint-200").mkdir()
    (tmp_path / "checkpoint-50").mkdir()
    (tmp_path / "checkpoint-foo").mkdir()
    (tmp_path / "final").mkdir()
    assert _latest_checkpoint(tmp_path) == str(tmp_path / "checkpoint-200")
    assert _latest_checkpoint(tmp_path / "nope") is None


def test_resolve_resume_priority(tmp_path: Path) -> None:
    (tmp_path / "checkpoint-100").mkdir()
    out = tmp_path
    assert _resolve_resume(True, None, out, None) == str(tmp_path / "checkpoint-100")
    assert _resolve_resume(False, str(tmp_path / "checkpoint-100"), out, None) == str(
        tmp_path / "checkpoint-100"
    )
    assert _resolve_resume(False, None, out, "auto") == str(tmp_path / "checkpoint-100")
    assert _resolve_resume(False, None, out, None) is None
    assert _resolve_resume(False, None, out, str(tmp_path / "x")) == str(tmp_path / "x")


def test_prepare_record_renders_messages() -> None:
    class FakeTokenizer:
        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):  # type: ignore[no-untyped-def]
            return "<|im_start|>system\n" + messages[0]["content"] + "<|im_end|>\n"

    messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "q"}]
    rendered = _render_messages(FakeTokenizer(), messages)
    assert rendered.startswith("<|im_start|>system\nsys")
    record = _prepare_record({"messages": messages}, FakeTokenizer())
    assert record["text"].startswith("<|im_start|>system\nsys")
    assert _prepare_record({"text": "hello"}, FakeTokenizer())["text"] == "hello"


def test_read_jsonl(tmp_path: Path) -> None:
    p = tmp_path / "x.jsonl"
    p.write_text('{"a":1}\n\n{"b":2}\n', encoding="utf-8")
    assert _read_jsonl(p) == [{"a": 1}, {"b": 2}]


def test_adapter_config_and_base_model(tmp_path: Path) -> None:
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "Qwen/Qwen2.5-Coder-0.5B-Instruct"}),
        encoding="utf-8",
    )
    assert (
        _read_adapter_config(adapter)["base_model_name_or_path"]
        == "Qwen/Qwen2.5-Coder-0.5B-Instruct"
    )
    assert _base_model(None, adapter, {}) == "Qwen/Qwen2.5-Coder-0.5B-Instruct"
    assert _base_model("X", adapter, {}) == "X"
    assert _base_model(None, tmp_path / "nope", {}) == "Qwen/Qwen2.5-Coder-1.5B-Instruct"


def test_resolve_merged_dir_relative(tmp_path: Path) -> None:
    # absolute path passthrough
    assert _resolve_merged_dir(str(tmp_path / "m"), {}) == tmp_path / "m"


def test_training_config_uses_sdpa_attention() -> None:
    """eager attention returns all-NaN fp16 logits on the GTX 1650 stack."""
    import yaml

    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load((root / "config" / "train.yaml").read_text(encoding="utf-8"))
    assert config["model"]["attn_implementation"] == "sdpa"
    assert config["training"]["fp16"] is False
    assert config["training"]["bf16"] is False
