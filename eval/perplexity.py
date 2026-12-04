"""Perplexity on the fixed test set: local base model vs. fine-tuned model.

No external API.  Both models are loaded locally in fp16/fp32 (no bf16).  The
same ChatML test examples and `max_length` are used.  Perplexity = exp(mean
per-token negative log-likelihood) over predicted tokens.  Nothing is invented;
if a model cannot be loaded the script fails instead of printing a number.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

BASE_MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
SEED = 42


@dataclass
class PerplexityResult:
    """Aggregate perplexity for one model."""

    model: str
    n_examples: int
    n_tokens: int
    total_nll: float
    mean_nll: float | None
    perplexity: float | None
    max_length: int
    dtype: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "n_examples": self.n_examples,
            "n_tokens": self.n_tokens,
            "total_nll": self.total_nll,
            "mean_nll": self.mean_nll,
            "perplexity": self.perplexity,
            "max_length": self.max_length,
            "dtype": self.dtype,
        }


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _example_text(record: dict[str, Any], tokenizer: Any) -> str:
    """Render test example as the exact ChatML used for training."""
    if record.get("text"):
        return record["text"]
    if record.get("messages"):
        if hasattr(tokenizer, "apply_chat_template"):
            return tokenizer.apply_chat_template(
                record["messages"], tokenize=False, add_generation_prompt=False
            )
        from app_core.prompts import messages_to_chatml

        return messages_to_chatml(record["messages"])
    if record.get("context") and record.get("question") and record.get("answer"):
        from app_core.prompts import messages_to_chatml, training_messages

        return messages_to_chatml(
            training_messages(record["context"], record["question"], record["answer"])
        )
    raise ValueError(f"cannot render example: {record}")


def _load_model(model_name: str, device: str, dtype: str) -> tuple[Any, Any, str]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if dtype in {"bfloat16", "bf16"}:
        raise ValueError("bf16 not supported on GTX 1650; use float16/float32")
    torch_dtype = torch.float16 if dtype == "float16" else torch.float32
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and torch_dtype == torch.float16:
        actual_dtype = "float16"
    else:
        actual_dtype = "float32"
        torch_dtype = torch.float32

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch_dtype).to(device)
    model.eval()
    return model, tokenizer, actual_dtype


def _score_model(
    *,
    model_name: str,
    records: Sequence[dict[str, Any]],
    max_length: int,
    device: str,
    dtype: str,
) -> PerplexityResult:
    import torch

    model, tokenizer, actual_dtype = _load_model(model_name, device, dtype)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    resolved_device = next(model.parameters()).device

    total_nll = 0.0
    n_tokens = 0

    for record in records:
        text = _example_text(record, tokenizer)
        encoded = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=max_length,
        )
        input_ids = encoded["input_ids"].to(resolved_device)
        attention_mask = encoded.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(resolved_device)
        seq_len = int(input_ids.shape[1])
        if seq_len < 2:
            continue

        labels = input_ids.clone()
        with torch.no_grad():
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
        loss = float(outputs.loss.detach().float().cpu().item())
        # HF causal-LM loss is mean over `seq_len - 1` predicted tokens
        # (no padding; no -100 here). Aggregate token-weighted.
        num_predicted = seq_len - 1
        if not math.isfinite(loss):
            raise RuntimeError(f"non-finite loss for model {model_name}")
        total_nll += loss * num_predicted
        n_tokens += num_predicted

    mean_nll = total_nll / n_tokens if n_tokens else None
    perplexity = math.exp(mean_nll) if mean_nll is not None else None

    return PerplexityResult(
        model=model_name,
        n_examples=len(records),
        n_tokens=n_tokens,
        total_nll=total_nll,
        mean_nll=mean_nll,
        perplexity=perplexity,
        max_length=max_length,
        dtype=actual_dtype,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point. `.venv-train`, local models only."""
    parser = argparse.ArgumentParser(description="Perplexity: base vs fine-tuned on test set.")
    parser.add_argument("--config", default=str(ROOT / "config" / "train.yaml"))
    parser.add_argument("--test-file", default=str(ROOT / "data" / "processed" / "test.jsonl"))
    parser.add_argument("--base-model", default=BASE_MODEL)
    parser.add_argument(
        "--fine-tuned-model", default=str(ROOT / "out" / "qwen2.5-coder-1.5b-sql-merged")
    )
    parser.add_argument("--results-dir", default=str(ROOT / "results"))
    parser.add_argument("--max-examples", type=int, default=300)
    parser.add_argument("--max-length", type=int, default=384)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--dtype", default="float16", choices=["float16", "float32"])
    parser.add_argument("--skip-base", action="store_true")
    parser.add_argument("--skip-fine-tuned", action="store_true")
    args = parser.parse_args(argv)

    test_path = Path(args.test_file)
    if not test_path.is_absolute():
        test_path = ROOT / test_path
    if not test_path.exists():
        raise FileNotFoundError(f"test set not found: {test_path}")

    records = _read_jsonl(test_path)
    if args.max_examples is not None and args.max_examples < len(records):
        import random

        rng = random.Random(args.seed)
        records = sorted(records, key=lambda _: rng.random())[: args.max_examples]

    results_dir = Path(args.results_dir)
    if not results_dir.is_absolute():
        results_dir = ROOT / results_dir
    results_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []

    if not args.skip_base:
        base = _score_model(
            model_name=args.base_model,
            records=records,
            max_length=args.max_length,
            device=args.device,
            dtype=args.dtype,
        )
        results.append({"role": "base", **base.to_dict()})
        print(f"[perplexity] base {args.base_model}: {base.perplexity}")

    if not args.skip_fine_tuned:
        fine = _score_model(
            model_name=args.fine_tuned_model,
            records=records,
            max_length=args.max_length,
            device=args.device,
            dtype=args.dtype,
        )
        results.append({"role": "fine_tuned", **fine.to_dict()})
        print(f"[perplexity] fine_tuned {args.fine_tuned_model}: {fine.perplexity}")

    base_ppl = next((r["perplexity"] for r in results if r["role"] == "base"), None)
    fine_ppl = next((r["perplexity"] for r in results if r["role"] == "fine_tuned"), None)
    payload = {
        "results": results,
        "base_perplexity": base_ppl,
        "fine_tuned_perplexity": fine_ppl,
        "delta": (fine_ppl - base_ppl) if base_ppl is not None and fine_ppl is not None else None,
        "test_file": str(test_path),
        "n_examples": len(records),
        "max_length": args.max_length,
        "note": "No number is reported unless the model was actually run.",
    }

    json_path = results_dir / "perplexity.json"
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
        handle.write("\n")

    csv_path = results_dir / "perplexity.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        fieldnames = [
            "role",
            "model",
            "n_examples",
            "n_tokens",
            "mean_nll",
            "perplexity",
            "max_length",
            "dtype",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in results:
            writer.writerow(row)

    md_path = results_dir / "perplexity.md"
    md = (
        "| Role | Model | N | Tokens | Mean NLL | Perplexity |\n"
        "|---|---|---|---|---|---|\n"
        + "\n".join(
            f"| {r['role']} | {r['model']} | {r['n_examples']} | {r['n_tokens']} | "
            f"{_fmt(r['mean_nll'])} | {_fmt(r['perplexity'])} |"
            for r in results
        )
        + "\n"
    )
    md_path.write_text(md, encoding="utf-8")

    print(f"[perplexity] wrote {json_path}")
    return 0


def _fmt(value: Any) -> str:
    return "TODO" if value is None else f"{value:.4f}"


if __name__ == "__main__":
    raise SystemExit(main())
