"""Merge a QLoRA adapter on CPU into an fp16 Hugging Face folder.

No external API.  Base model + adapter are loaded in float16 on CPU,
``PeftModel.merge_and_unload()`` removes LoRA, and the merged model is saved
with ``safe_serialization`` for conversion to GGUF Q4_K_M (see
``train/quantize_gguf.md``).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

BASE_MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"


def _load_yaml(path: str | Path) -> dict[str, Any]:
    import yaml

    config_path = Path(path)
    if not config_path.is_absolute() and not config_path.exists():
        config_path = ROOT / config_path
    with config_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    return data if isinstance(data, dict) else {}


def _cfg(config: dict[str, Any], dotted: str, default: Any = None) -> Any:
    current: Any = config
    for part in dotted.split("."):
        if not isinstance(current, dict) or part not in current:
            return default
        current = current[part]
    return current


def _read_adapter_config(adapter_path: Path) -> dict[str, Any]:
    """Read PEFT adapter_config.json if present."""
    config_file = adapter_path / "adapter_config.json"
    if not config_file.exists():
        return {}
    with config_file.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _resolve_adapter(adapter: str | None, config: dict[str, Any]) -> Path:
    if adapter:
        return Path(adapter).expanduser()
    output_dir = Path(_cfg(config, "training.output_dir", "out/qwen2.5-coder-1.5b-sql-lora"))
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    final = output_dir / "final"
    if (final / "adapter_config.json").exists():
        return final
    return output_dir


def _resolve_merged_dir(merged_dir: str | None, config: dict[str, Any]) -> Path:
    value = merged_dir or _cfg(config, "merge.merged_dir", "out/qwen2.5-coder-1.5b-sql-merged")
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = ROOT / path
    return path


def _base_model(
    base_model: str | None,
    adapter_path: Path,
    config: dict[str, Any],
) -> str:
    if base_model:
        return base_model
    adapter_config = _read_adapter_config(adapter_path)
    if adapter_config.get("base_model_name_or_path"):
        return str(adapter_config["base_model_name_or_path"])
    return str(_cfg(config, "model.base_model", BASE_MODEL))


def merge_lora(
    *,
    base_model: str,
    adapter_path: Path,
    merged_dir: Path,
    trust_remote_code: bool = False,
) -> Path:
    """Load base + adapter in fp16 on CPU, merge, and save fp16 HF weights."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not adapter_path.exists():
        raise FileNotFoundError(f"adapter not found: {adapter_path}")

    print(f"[merge] base_model={base_model}")
    print(f"[merge] adapter={adapter_path}")
    print(f"[merge] merged_dir={merged_dir}")
    print("[merge] CPU merge in float16; no bf16; no CUDA required")

    tokenizer = AutoTokenizer.from_pretrained(
        base_model,
        trust_remote_code=trust_remote_code,
    )

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.float16,
        device_map="cpu",
        low_cpu_mem_usage=True,
        trust_remote_code=trust_remote_code,
    )
    model.to("cpu")

    peft_model = PeftModel.from_pretrained(
        model,
        str(adapter_path),
        torch_dtype=torch.float16,
    )
    peft_model.to("cpu")

    merged = peft_model.merge_and_unload()
    merged.to("cpu")
    merged.save_pretrained(str(merged_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(merged_dir))

    print(f"[merge] saved merged fp16 HF model + tokenizer to {merged_dir}")
    return merged_dir


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Merge QLoRA adapter on CPU -> fp16 HF folder.")
    parser.add_argument("--config", default=str(ROOT / "config" / "train.yaml"))
    parser.add_argument("--base-model", default=None)
    parser.add_argument(
        "--adapter", default=None, help="LoRA adapter dir (default: training.output_dir/final)."
    )
    parser.add_argument(
        "--merged-dir", default=None, help="Output HF dir (default: merge.merged_dir)."
    )
    args = parser.parse_args(argv)

    config = _load_yaml(args.config)
    adapter_path = _resolve_adapter(args.adapter, config)
    merged_dir = _resolve_merged_dir(args.merged_dir, config)
    base_model = _base_model(args.base_model, adapter_path, config)
    trust_remote_code = bool(_cfg(config, "model.trust_remote_code", False))

    merged_dir.mkdir(parents=True, exist_ok=True)
    merge_lora(
        base_model=base_model,
        adapter_path=adapter_path,
        merged_dir=merged_dir,
        trust_remote_code=trust_remote_code,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
